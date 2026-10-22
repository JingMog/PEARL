"""
Teacher-Student Multi-Agent Loop for RL Training.

This module implements a multi-agent interaction where:
- Teacher model (actor model, being optimized) guides the student
- Student model (fixed, inference only) attempts to solve problems with cognitive simulation
- Reward is based on student's final answer correctness
- Only teacher model is optimized through RL

Dialogue flow:
User Question → Teacher Guidance → Student Answer → Teacher Guidance → ... → Student Final Answer

Student Simulator Types:
- freedom: Direct multi-turn conversation without behavior prediction
- cogsim: Full cognitive simulation with behavior prediction and controlled generation
- simplesim: Simplified simulation with student portrait but no behavior prediction
"""

import logging
import os
import random
import re
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import networkx as nx
import numpy as np
from transformers import AutoProcessor, AutoTokenizer

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopOutput,
    AgentLoopMetrics,
    AsyncLLMServerManager,
    DictConfigWrap,
    register,
)
from verl.experimental.agent_loop.teacher_student_prompt import TeacherStudentPrompts
from verl.utils.chat_template import initialize_system_prompt
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.utils.reward_score import gsm8k
from verl.utils.knowledge_graph_loader import get_knowledge_graph_loader, KnowledgeGraphLoader

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def detect_language(text: str) -> str:
    """
    Detect if text contains Chinese characters.
    Returns 'zh' if Chinese is detected, 'en' otherwise.
    """
    # Check for Chinese characters (CJK Unified Ideographs range)
    chinese_pattern = re.compile(r'[\u4e00-\u9fff]+')
    if chinese_pattern.search(text):
        return 'zh'
    return 'en'


# ========================= Data Classes =========================
@dataclass
class StudentInfo:
    """Student context information."""
    question: str


@dataclass
class TeacherInfo:
    """Teacher context information."""
    question: str
    answer: str
    solution: str
    difficulties: str


@dataclass
class KnowledgeNode:
    """Knowledge graph node."""
    name: str
    mastery_level: str  # "Good", "Fair", "Poor"
    description: str


@dataclass
class KnowledgeEdge:
    """Knowledge graph edge."""
    source: str
    target: str
    relation: str  # "Prerequisite-of", "Used_for", "Hyponym-of", "Part-of"


# ========================= State Machine =========================
class TeacherStudentState(Enum):
    """States for teacher-student interaction state machine."""
    PENDING = "pending"
    TEACHER_GENERATING = "teacher_generating"
    STUDENT_GENERATING = "student_generating"
    EVALUATING = "evaluating"
    TERMINATED = "terminated"


# ========================= Agent Data =========================
class TeacherStudentData:
    """Encapsulates all state variables for teacher-student agent loop."""

    def __init__(
        self,
        messages: List[Dict[str, Any]],
        ground_truth: str,
        metrics: Dict[str, Any],
        request_id: str,
        max_turns: int = 10,
    ):
        self.messages = messages  # Full conversation history
        self.ground_truth = ground_truth
        self.metrics = metrics
        self.request_id = request_id
        self.max_turns = max_turns

        # Token tracking for teacher (actor model being optimized)
        self.initial_prompt_ids: List[int] = []  # Initial prompt before any generation
        self.prompt_ids: List[int] = []  # Full sequence including all generations
        self.response_ids: List[int] = []
        self.response_mask: List[int] = []  # 1 for teacher tokens, 0 for student/user tokens
        self.response_logprobs: List[float] = []

        # Turn tracking
        self.teacher_turns = 0
        self.student_turns = 0
        self.total_turns = 0

        # Reward tracking
        self.turn_rewards: List[float] = []
        self.final_reward: Optional[float] = None
        
        # Student's last response for evaluation
        self.student_last_response: str = ""
        
        # Conversation history in (speaker, content) format for student simulator
        self.history: List[Tuple[str, str]] = []

        # Extra fields
        self.extra_fields: Dict[str, Any] = {}


# ========================= Student Simulator =========================
class StudentSimulator:
    """
    Student cognitive simulator that predicts and generates student behavior
    based on student portrait and knowledge graph.
    """

    def __init__(
        self,
        server_manager: AsyncLLMServerManager,
        tokenizer: AutoTokenizer,
        language: str = "zh",
    ):
        self.server_manager = server_manager
        self.tokenizer = tokenizer
        self.language = language
        self.prompts = TeacherStudentPrompts()
        
        # Knowledge graph
        self.knowledge_graph: Optional[nx.DiGraph] = None
        self._current_seed: Optional[int] = None  # Seed for mastery level initialization
        
        # Student portrait
        self.student_portrait: Dict[str, str] = {}
        self.study_phase: str = ""

    def generate_student_portrait(self, study_phase: str = "", seed: Optional[int] = None) -> Dict[str, str]:
        """Generate random student portrait.
        
        Args:
            study_phase: The study phase/subject of the student.
            seed: Random seed for reproducibility. If provided, ensures same portrait
                  for same seed (used for GRPO group sampling consistency).
        """
        self.study_phase = study_phase
        
        # Set random seed if provided (for GRPO group sampling consistency)
        if seed is not None:
            random.seed(seed)
        
        if self.language == "zh":
            portrait_config = {
                "积极程度": {"低": 1, "中": 1, "高": 1},
                "学习毅力": {"低": 1, "中": 1, "高": 1},
                "理解能力": {"低": 1, "中": 1, "高": 1},
                "表达能力": {"低": 1, "中": 1, "高": 1},
                "注意力": {"低": 1, "中": 1, "高": 1},
            }
        else:
            portrait_config = {
                "Activeness": {"Low": 1, "Medium": 1, "High": 1},
                "Perseverance": {"Low": 1, "Medium": 1, "High": 1},
                "Comprehension": {"Low": 1, "Medium": 1, "High": 1},
                "Expression": {"Low": 1, "Medium": 1, "High": 1},
                "Attention": {"Low": 1, "Medium": 1, "High": 1},
            }

        student_portrait = {}
        for item, choices in portrait_config.items():
            values = list(choices.keys())
            weights = list(choices.values())
            student_portrait[item] = random.choices(values, weights=weights, k=1)[0]
        
        self.student_portrait = student_portrait
        
        # Reset random seed to avoid affecting other random operations
        if seed is not None:
            random.seed()
        
        return student_portrait

    def load_knowledge_graph(self, knowledge_data: Dict[str, Any], seed: Optional[int] = None) -> None:
        """
        Load knowledge graph from dataset.
        
        Args:
            knowledge_data: Knowledge graph data with nodes and edges.
            seed: Random seed for reproducibility when initializing mastery levels.
                  Used for GRPO group sampling consistency.
        
        Expected format:
        {
            "nodes": [
                {"name": "知识点A", "mastery_level": "Good", "description": "..."},
                {"name": "知识点B", "mastery_level": "Fair", "description": "..."},
            ],
            "edges": [
                {"source": "知识点A", "target": "知识点B", "relation": "Prerequisite-of"},
            ]
        }
        """
        # Store seed for use in _init_mastery_levels
        self._current_seed = seed
        self.knowledge_graph = nx.DiGraph()
        
        # Add nodes
        nodes = knowledge_data.get("nodes", [])
        for node in nodes:
            self.knowledge_graph.add_node(
                node["name"],
                mastery_level=node.get("mastery_level", "Fair"),
                description=node.get("description", "")
            )
        
        # Add edges
        edges = knowledge_data.get("edges", [])
        for edge in edges:
            self.knowledge_graph.add_edge(
                edge["source"],
                edge["target"],
                relation=edge.get("relation", "")
            )
        
        # If no mastery levels provided, initialize randomly
        if nodes and edges and len(nodes) > 0 and len(edges) > 0:
            self._init_mastery_levels(seed=self._current_seed)

    def _init_mastery_levels(self, seed: Optional[int] = None) -> None:
        """Initialize mastery levels based on node in-degree (heuristic)."""
        if self.knowledge_graph is None:
            return
        
        # Set random seed if provided (for GRPO group sampling consistency)
        if seed is not None:
            np.random.seed(seed)
            
        levels = ["Poor", "Fair", "Good"]
        in_degrees = dict(self.knowledge_graph.in_degree())
        max_degree = max(list(in_degrees.values())) + 1e-6
        
        # Normalize degrees
        norm_degrees = {k: v / max_degree for k, v in in_degrees.items()}
        
        # Higher in-degree -> harder concept -> lower mastery probability
        centers = {"Good": 0.2, "Fair": 0.5, "Poor": 0.8}
        sigma = 0.3
        
        for node in self.knowledge_graph.nodes:
            d = norm_degrees.get(node, 0.5)
            probs = {}
            for level, mu in centers.items():
                probs[level] = np.exp(-((d - mu) ** 2) / (2 * sigma ** 2))
            total = sum(probs.values())
            probs = {k: v / total for k, v in probs.items()}
            
            chosen_level = np.random.choice(levels, p=list(probs.values()))
            self.knowledge_graph.nodes[node]["mastery_level"] = chosen_level
        
        # Reset random seed to avoid affecting other random operations
        if seed is not None:
            np.random.seed()

    def get_knowledge_description(self) -> str:
        """Generate text description of knowledge graph."""
        if self.knowledge_graph is None:
            return "无知识图谱信息" if self.language == "zh" else "No knowledge graph available"

        nodes = self.knowledge_graph.nodes
        edges = self.knowledge_graph.edges

        nodes_desc = ""
        for n in nodes:
            mastery = nodes[n].get('mastery_level', 'Fair')
            desc = nodes[n].get('description', '')
            nodes_desc += f"({n}, {mastery}, {desc})\n"

        edges_desc = ""
        for e in edges:
            source, target = e
            relation = edges[e].get('relation', '')
            edges_desc += f"({source}, {target}, {relation})\n"

        # Select template based on language
        template = (self.prompts.KNOWLEDGE_DESCRIPTION_TEMPLATE_ZH
                   if self.language == "zh"
                   else self.prompts.KNOWLEDGE_DESCRIPTION_TEMPLATE_EN)

        return template.format(
            node_description=nodes_desc,
            edge_description=edges_desc
        )

    def get_student_system_prompt(self, simulator_type: str) -> str:
        """Get student system prompt based on simulator type and language."""
        if simulator_type == "simplesim":
            template = (self.prompts.STUDENT_SIMPLESIM_PROMPT_ZH
                       if self.language == "zh"
                       else self.prompts.STUDENT_SIMPLESIM_PROMPT_EN)
            return template.format(study_phase=self.study_phase)
        else:
            template = (self.prompts.STUDENT_SYSTEM_PROMPT_ZH
                       if self.language == "zh"
                       else self.prompts.STUDENT_SYSTEM_PROMPT_EN)
            return template.format(
                study_phase=self.study_phase,
                student_portrait=self.student_portrait
            )

    async def predict_behavior(
        self,
        history: List[Tuple[str, str]],
        sampling_params: Dict[str, Any],
    ) -> str:
        """Predict student behavior based on portrait and knowledge graph."""
        history_str = str(history)
        portrait_str = str(self.student_portrait)

        # Get latest teacher question
        teacher_questions = [item[1] for item in history if item[0] == 'teacher']
        question = teacher_questions[-1] if teacher_questions else ""

        knowledge_desc = self.get_knowledge_description()

        # Select prompt based on language
        prompt_template = (self.prompts.BEHAVIOR_PREDICT_PROMPT_ZH
                          if self.language == "zh"
                          else self.prompts.BEHAVIOR_PREDICT_PROMPT_EN)

        prompt = prompt_template.format(
            history=history_str,
            user_profile=portrait_str,
            knowledge_graph=knowledge_desc,
            question=question
        )

        messages = [{"role": "user", "content": prompt}]
        prompt_ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
        )

        output = await self.server_manager.generate_student(
            request_id=uuid4().hex,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
        )

        pred_behavior = self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
        return pred_behavior

    async def evaluate_behavior_similarity(
        self,
        history: List[Tuple[str, str]],
        control_response: str,
        pred_behavior: str,
        sampling_params: Dict[str, Any],
    ) -> str:
        """Evaluate similarity between generated response and predicted behavior."""
        # Select prompt based on language
        prompt_template = (self.prompts.BEHAVIOR_SIMILARITY_EVAL_PROMPT_ZH
                          if self.language == "zh"
                          else self.prompts.BEHAVIOR_SIMILARITY_EVAL_PROMPT_EN)

        eval_prompt = prompt_template.format(
            history=str(history),
            pred_behavior=pred_behavior,
            control_response=control_response
        )

        messages = [{"role": "user", "content": eval_prompt}]
        prompt_ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
        )

        output = await self.server_manager.generate_student(
            request_id=uuid4().hex,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
        )

        return self.tokenizer.decode(output.token_ids, skip_special_tokens=True)

    async def generate_controlled_response(
        self,
        history: List[Tuple[str, str]],
        pred_behavior: str,
        sampling_params: Dict[str, Any],
        refine_times: int = 2,
        threshold: int = 4,
    ) -> Tuple[str, str]:
        """
        Generate student response that matches predicted behavior.
        Uses iterative refinement to improve behavior consistency.
        """
        history_info = "".join([f"{item[0]}: {item[1]}\n\n" for item in history])

        best_score = -1
        best_response = ""
        best_evaluate = ""

        # Select prompts based on language
        behavior_response_template = (self.prompts.STUDENT_BEHAVIOR_RESPONSE_PROMPT_ZH
                                     if self.language == "zh"
                                     else self.prompts.STUDENT_BEHAVIOR_RESPONSE_PROMPT_EN)
        refine_template = (self.prompts.STUDENT_BEHAVIOR_REFINE_PROMPT_ZH
                          if self.language == "zh"
                          else self.prompts.STUDENT_BEHAVIOR_REFINE_PROMPT_EN)

        for i in range(refine_times):
            # Build prompt
            prompt = behavior_response_template.format(
                study_phase=self.study_phase,
                student_portrait=self.student_portrait,
                pred_behavior=pred_behavior,
                history=history_info,
            )

            # Add refinement hint if we have previous attempts
            if best_response and best_evaluate:
                prompt += refine_template.format(
                    pre_response=best_response,
                    evaluate=best_evaluate
                )
            
            messages = [{"role": "user", "content": prompt}]
            prompt_ids = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
            )
            
            output = await self.server_manager.generate_student(
                request_id=uuid4().hex,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
            )
            
            control_response = self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
            
            # Evaluate similarity
            evaluate = await self.evaluate_behavior_similarity(
                history, control_response, pred_behavior, sampling_params
            )
            
            # Parse score
            try:
                score_match = re.search(r'\((\d+)<sep>', evaluate)
                score = int(score_match.group(1)) if score_match else 1
            except:
                score = 1
            
            # Track best response
            if score >= best_score:
                best_score = score
                best_response = control_response
                best_evaluate = evaluate
            
            # Early stop if threshold met
            if score >= threshold:
                break
        
        return best_response, best_evaluate


# ========================= Main Agent Loop =========================
@register("teacher_student_agent")
class TeacherStudentAgentLoop(AgentLoopBase):
    """
    Multi-agent loop where teacher guides student to solve problems.
    
    The teacher model is the actor being trained, and the student model is fixed.
    Reward is computed based on the student's final answer correctness.
    
    Supports three simulator types:
    - freedom: Direct conversation without behavior prediction
    - cogsim: Full cognitive simulation with behavior prediction
    - simplesim: Simplified simulation with student portrait
    """

    def __init__(
        self,
        trainer_config: DictConfigWrap,
        server_manager: AsyncLLMServerManager,
        tokenizer: AutoTokenizer,
        processor: AutoProcessor,
        **kwargs,
    ):
        super().__init__(trainer_config, server_manager, tokenizer, processor, **kwargs)
        config = trainer_config.config
        # breakpoint()
        # Multi-agent configuration
        multi_agent_config = config.actor_rollout_ref.rollout.get("multi_agent", {})
        self.max_turns = multi_agent_config.get("max_turns", 10)
        self.simulator_type = multi_agent_config.get("simulator_type", "cogsim")  # freedom, cogsim, simplesim
        self.language = multi_agent_config.get("language", "zh")
        self.behavior_refine_times = multi_agent_config.get("behavior_refine_times", 1)
        self.behavior_threshold = multi_agent_config.get("behavior_threshold", 4)
        
        # Length limits
        self.prompt_length = config.actor_rollout_ref.rollout.prompt_length
        self.response_length = config.actor_rollout_ref.rollout.response_length
        
        # Chat template settings
        self.apply_chat_template_kwargs = config.data.get("apply_chat_template_kwargs", {})
        self.system_prompt = initialize_system_prompt(self.tokenizer, **self.apply_chat_template_kwargs)

        # Prompts
        self.prompts = TeacherStudentPrompts()
        
        # Teacher system prompt
        self.teacher_system_prompt = self.prompts.TEACHER_SYSTEM_PROMPT_ZH if self.language == "zh" else self.prompts.TEACHER_SYSTEM_PROMPT_EN

        # Initialize student simulator
        self.student_simulator = StudentSimulator(
            server_manager=server_manager,
            tokenizer=tokenizer,
            language=self.language,
        )

        # Initialize knowledge graph loader for pre-extracted knowledge graphs
        self.knowledge_graph_path = multi_agent_config.get("knowledge_graph_path", None)
        self.knowledge_graph_loader: Optional[KnowledgeGraphLoader] = None
        if self.knowledge_graph_path:
            logger.info(f"Loading pre-extracted knowledge graphs from {self.knowledge_graph_path}")
            self.knowledge_graph_loader = get_knowledge_graph_loader(self.knowledge_graph_path)
            logger.info(f"Loaded {len(self.knowledge_graph_loader)} knowledge graphs")

    @rollout_trace_op
    async def run(self, sampling_params: Dict[str, Any], **kwargs) -> AgentLoopOutput:
        """Run teacher-student interaction loop."""
        # Extract initial messages and ground truth
        messages = list(kwargs["raw_prompt"])
        ground_truth = kwargs.get("extra_info", {}).get("ground_truth", "")
        if not ground_truth:
            ground_truth = kwargs.get("reward_model", {}).get("ground_truth", "")
        
        # breakpoint()

        # Extract question for knowledge graph lookup
        question = ""
        for msg in messages:
            if msg.get("role") == "user":
                question = msg.get("content", "")
                break

        # Detect language from question
        detected_language = detect_language(question)
        # logger.debug(f"Detected language: {detected_language} for question: {question[:50]}...")

        # Dynamically set student simulator language
        self.student_simulator.language = detected_language

        # Extract item ID for knowledge graph lookup
        item_id = kwargs.get("extra_info", {}).get("id", "")
        if not item_id:
            item_id = kwargs.get("id", "")

        # Try to load knowledge graph from pre-extracted file first
        knowledge_data = {}
        if self.knowledge_graph_loader is not None:
            knowledge_data = self.knowledge_graph_loader.get_knowledge_graph(
                item_id=str(item_id) if item_id else None,
                question=question
            )
            # if knowledge_data.get("nodes"):
            #     logger.debug(f"Loaded pre-extracted knowledge graph for item {item_id}")

        # Fallback to knowledge graph from dataset if not found in pre-extracted file
        if not knowledge_data.get("nodes"):
            knowledge_data = kwargs.get("extra_info", {}).get("knowledge_graph", {})
            if not knowledge_data:
                knowledge_data = kwargs.get("knowledge_graph", {})

        # Extract study phase/subject
        study_phase = kwargs.get("extra_info", {}).get("subject", "")
        if not study_phase:
            # Use default based on detected language
            study_phase = kwargs.get("subject", "初中" if detected_language == "zh" else "middle school")

        
        # Compute random seed from item_id for GRPO group sampling consistency
        # This ensures same query gets same student portrait and knowledge mastery levels
        if item_id:
            random_seed = hash(str(item_id)) % (2**31)  # Use item_id hash as seed
        else:
            random_seed = hash(question) % (2**31)  # Fallback to question hash

        metrics = {}
        request_id = uuid4().hex

        # Create agent data
        agent_data = TeacherStudentData(
            messages=messages,
            ground_truth=ground_truth,
            metrics=metrics,
            request_id=request_id,
            max_turns=self.max_turns,
        )
        
        # Store detected language for later use
        agent_data.extra_fields["detected_language"] = detected_language

        # Initialize student simulator
        # breakpoint()
        self.student_simulator.generate_student_portrait(study_phase, seed=random_seed)
        if knowledge_data:
            self.student_simulator.load_knowledge_graph(knowledge_data, seed=random_seed)

        # Store simulator info for debugging
        agent_data.extra_fields["student_portrait"] = self.student_simulator.student_portrait
        agent_data.extra_fields["simulator_type"] = self.simulator_type
        # Initialize simulator_info as empty list to ensure all samples have this field
        agent_data.extra_fields["simulator_info"] = []

        # State machine loop
        state = TeacherStudentState.PENDING
        while state != TeacherStudentState.TERMINATED:
            if state == TeacherStudentState.PENDING:
                state = await self._handle_pending_state(agent_data, sampling_params)
            elif state == TeacherStudentState.TEACHER_GENERATING:
                state = await self._handle_teacher_generating(agent_data, sampling_params)
            elif state == TeacherStudentState.STUDENT_GENERATING:
                state = await self._handle_student_generating(agent_data, sampling_params)
            elif state == TeacherStudentState.EVALUATING:
                state = await self._handle_evaluating(agent_data)
            else:
                logger.error(f"Invalid state: {state}")
                state = TeacherStudentState.TERMINATED
        # breakpoint()
        # Build output
        return self._build_output(agent_data)

    async def _handle_pending_state(
        self, agent_data: TeacherStudentData, sampling_params: Dict[str, Any]
    ) -> TeacherStudentState:
        """Initialize the conversation with teacher's first guidance."""
        # Extract question from messages
        question = ""
        for msg in agent_data.messages: # find the first user messgae (question)
            if msg["role"] == "user":
                question = msg["content"]
                break

        # Initialize history with student's question
        agent_data.history = [("student", question)]

        # Get detected language from agent_data
        detected_language = agent_data.extra_fields.get("detected_language", "zh")

        # Build initial prompt for teacher with detected language
        teacher_messages = self._build_teacher_messages(
            agent_data.messages, agent_data.ground_truth, detected_language
        )
        
        # Tokenize the initial prompt
        initial_prompt_ids = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.apply_chat_template(
                teacher_messages,
                add_generation_prompt=True,
                tokenize=True,
                **self.apply_chat_template_kwargs,
            ),
        )
        
        # Store initial prompt separately
        agent_data.initial_prompt_ids = list(initial_prompt_ids)
        agent_data.prompt_ids = list(initial_prompt_ids)
        
        return TeacherStudentState.TEACHER_GENERATING

    async def _handle_teacher_generating(
        self, agent_data: TeacherStudentData, sampling_params: Dict[str, Any]
    ) -> TeacherStudentState:
        """Teacher generates guidance for the student."""
        # Generate teacher response using teacher server
        with simple_timer("teacher_generate", agent_data.metrics):
            output = await self.server_manager.generate_teacher(
                request_id=agent_data.request_id,
                prompt_ids=agent_data.prompt_ids,
                sampling_params=sampling_params,
            )
        # breakpoint()
        agent_data.teacher_turns += 1
        agent_data.total_turns += 1

        # Decode teacher response
        teacher_response_ids = output.token_ids
        teacher_response = await self.loop.run_in_executor(
            None, lambda: self.tokenizer.decode(teacher_response_ids, skip_special_tokens=True)
        )

        # Update token tracking - teacher tokens are masked as 1 (being optimized)
        agent_data.prompt_ids = agent_data.prompt_ids + list(teacher_response_ids)
        agent_data.response_mask.extend([1] * len(teacher_response_ids))
        if output.log_probs:
            agent_data.response_logprobs.extend(output.log_probs)

        # Add teacher message to conversation
        agent_data.messages.append({"role": "assistant", "content": teacher_response})
        agent_data.history.append(("teacher", teacher_response))

        # Check for [END] termination
        if self._conversation_end(teacher_response):
            # Let student give final answer
            return TeacherStudentState.EVALUATING

        # Check length/turn limits
        if len(agent_data.response_mask) >= self.response_length:
            return TeacherStudentState.EVALUATING
        if agent_data.total_turns >= agent_data.max_turns:
            return TeacherStudentState.EVALUATING

        # Prepare for student response
        return TeacherStudentState.STUDENT_GENERATING

    async def _handle_student_generating(
        self, agent_data: TeacherStudentData, sampling_params: Dict[str, Any]
    ) -> TeacherStudentState:
        """Student generates response based on teacher's guidance."""
        with simple_timer("student_generate", agent_data.metrics):
            if self.simulator_type == "cogsim":
                student_response = await self._generate_cogsim_response(
                    agent_data, sampling_params
                )
            elif self.simulator_type == "simplesim": # TODO: 这部分还未检查
                student_response = await self._generate_simplesim_response(
                    agent_data, sampling_params
                )
            else:  # freedom # TODO: 这部分还未检查
                student_response = await self._generate_freedom_response(
                    agent_data, sampling_params
                )
        
        agent_data.student_turns += 1
        agent_data.total_turns += 1
        agent_data.student_last_response = student_response

        # Add student response to history
        agent_data.history.append(("student", student_response))

        # Get detected language from agent_data
        detected_language = agent_data.extra_fields.get("detected_language", "zh")

        # Add student response as user message (from teacher's perspective)
        student_msg = f"[学生]: {student_response}" if detected_language == "zh" else f"[Student]: {student_response}"
        agent_data.messages.append({"role": "user", "content": student_msg})

        # Tokenize student response to add to prompt (as user input for teacher)
        # These tokens are masked as 0 (not being optimized)
        user_message = [{"role": "user", "content": student_msg}]
        student_token_ids = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.apply_chat_template(
                user_message,
                add_generation_prompt=True,
                tokenize=True,
                **self.apply_chat_template_kwargs,
            ),
        )
        
        # Remove system prompt tokens if present
        if self.system_prompt:
            student_token_ids = student_token_ids[len(self.system_prompt):]

        agent_data.prompt_ids = agent_data.prompt_ids + list(student_token_ids)
        agent_data.response_mask.extend([0] * len(student_token_ids))
        if agent_data.response_logprobs:
            agent_data.response_logprobs.extend([0.0] * len(student_token_ids))

        # Check termination conditions
        if len(agent_data.response_mask) >= self.response_length:
            return TeacherStudentState.EVALUATING
        if agent_data.total_turns > agent_data.max_turns:
            return TeacherStudentState.EVALUATING

        # Evaluate student's answer
        reward = self._compute_reward(student_response, agent_data.ground_truth)
        agent_data.turn_rewards.append(reward)

        # if reward == 1.0:
        #     # Student got it right, terminate
        #     agent_data.final_reward = reward
        #     return TeacherStudentState.TERMINATED
        # else:
        #     # Continue teaching
        return TeacherStudentState.TEACHER_GENERATING

    async def _generate_cogsim_response(
        self, agent_data: TeacherStudentData, sampling_params: Dict[str, Any]
    ) -> str:
        """Generate student response using cognitive simulation."""
        # Predict behavior
        # breakpoint()
        pred_behavior = await self.student_simulator.predict_behavior(
            agent_data.history, sampling_params
        )
        
        # Generate controlled response
        response, evaluate = await self.student_simulator.generate_controlled_response(
            agent_data.history,
            pred_behavior,
            sampling_params,
            refine_times=self.behavior_refine_times,
            threshold=self.behavior_threshold,
        )
        
        # Store simulation info
        agent_data.extra_fields["simulator_info"].append({
            "pred_behavior": pred_behavior,
            "response": response,
            "evaluate": evaluate,
        })
        
        return response

    async def _generate_simplesim_response(
        self, agent_data: TeacherStudentData, sampling_params: Dict[str, Any]
    ) -> str:
        """Generate student response using simplified simulation."""
        # Get detected language from agent_data
        detected_language = agent_data.extra_fields.get("detected_language", "zh")

        # Build student messages
        student_system = self.student_simulator.get_student_system_prompt("simplesim")
        student_messages = self._build_student_messages(
            agent_data.messages, student_system, detected_language
        )
        
        # Tokenize
        student_prompt_ids = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.apply_chat_template(
                student_messages,
                add_generation_prompt=True,
                tokenize=True,
                **self.apply_chat_template_kwargs,
            ),
        )
        
        # Generate
        output = await self.server_manager.generate_student(
            request_id=agent_data.request_id + "_student",
            prompt_ids=student_prompt_ids,
            sampling_params=sampling_params,
        )
        
        response = await self.loop.run_in_executor(
            None, lambda: self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
        )
        
        return response

    async def _generate_freedom_response(
        self, agent_data: TeacherStudentData, sampling_params: Dict[str, Any]
    ) -> str:
        """Generate student response using free-form conversation."""
        # Get detected language from agent_data
        detected_language = agent_data.extra_fields.get("detected_language", "zh")

        # Build student messages with portrait
        student_system = self.student_simulator.get_student_system_prompt("freedom")
        student_messages = self._build_student_messages(
            agent_data.messages, student_system, detected_language
        )
        
        # Tokenize
        student_prompt_ids = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.apply_chat_template(
                student_messages,
                add_generation_prompt=True,
                tokenize=True,
                **self.apply_chat_template_kwargs,
            ),
        )
        
        # Generate
        output = await self.server_manager.generate_student(
            request_id=agent_data.request_id + "_student",
            prompt_ids=student_prompt_ids,
            sampling_params=sampling_params,
        )
        
        response = await self.loop.run_in_executor(
            None, lambda: self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
        )
        
        return response

    async def _handle_evaluating(self, agent_data: TeacherStudentData) -> TeacherStudentState:
        """Evaluate the final student response and compute reward."""
        # If we haven't computed final reward yet
        if agent_data.final_reward is None:
            # Generate final answer from student
            # final_response = await self._generate_final_answer(agent_data)c
            # agent_data.student_last_response = final_response
            final_response = ""
            agent_data.student_last_response = final_response # 这个暂时没用, 生成的逻辑也有小问题
            agent_data.extra_fields["final_solution"] = final_response
            
            agent_data.final_reward = self._compute_reward(
                final_response, agent_data.ground_truth
            )
        
        return TeacherStudentState.TERMINATED

    async def _generate_final_answer(self, agent_data: TeacherStudentData) -> str:
        """Generate student's final answer after teaching ends."""
        # Get detected language from agent_data
        detected_language = agent_data.extra_fields.get("detected_language", "zh")

        # Add prompt for final answer
        history = deepcopy(agent_data.history)
        if detected_language == "zh":
            history.append(("teacher", "回答得很棒！现在你来重新做一下这道题吧。"))
        else:
            history.append(("teacher", "Great job! Now, please solve this problem again."))

        # Build messages
        question = ""
        for msg in agent_data.messages:
            if msg["role"] == "user" and not msg["content"].startswith("["):
                question = msg["content"]
                break

        student_system = self.student_simulator.get_student_system_prompt("simplesim")
        messages = [{"role": "system", "content": student_system}]
        messages.append({"role": "user", "content": question})

        for speaker, content in history:
            if speaker == "student":
                messages.append({"role": "assistant", "content": content})
            else:
                messages.append({"role": "user", "content": content})
        
        # Tokenize and generate
        prompt_ids = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                **self.apply_chat_template_kwargs,
            ),
        )
        
        # Use lower temperature for final answer
        final_sampling_params = {"temperature": 0.3, "top_p": 0.9}
        
        output = await self.server_manager.generate_student(
            request_id=agent_data.request_id + "_final",
            prompt_ids=prompt_ids,
            sampling_params=final_sampling_params,
        )
        
        response = await self.loop.run_in_executor(
            None, lambda: self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
        )
        
        return response

    def _conversation_end(self, teacher_msg: str) -> bool:
        """Check if teacher signals end of conversation."""
        return "[END]" in teacher_msg[-50:]

    def _build_teacher_messages(
        self, messages: List[Dict[str, Any]], ground_truth: str, language: str = "zh"
    ) -> List[Dict[str, Any]]:
        """Build messages for teacher with appropriate system prompt based on language."""
        # Build teacher info
        question = ""
        for msg in messages:
            if msg["role"] == "user":
                question = msg["content"]
                break

        # Select template based on language
        teacher_info_template = (self.prompts.TEACHER_INFO_TEMPLATE_ZH
                                if language == "zh"
                                else self.prompts.TEACHER_INFO_TEMPLATE_EN)

        teacher_info = teacher_info_template.format(
            question=question,
            answer=ground_truth,
            solution="",
            difficulties=""
        )

        # Select teacher system prompt based on language
        teacher_system_prompt = (self.prompts.TEACHER_SYSTEM_PROMPT_ZH
                                if language == "zh"
                                else self.prompts.TEACHER_SYSTEM_PROMPT_EN)

        teacher_messages = [
            {"role": "system", "content": teacher_system_prompt},
            {"role": "user", "content": teacher_info}
        ]

        # Add conversation history
        for msg in messages:
            if msg["role"] == "system":
                continue
            teacher_messages.append(msg)

        return teacher_messages

    def _build_student_messages(
        self, messages: List[Dict[str, Any]], student_system: str, language: str = "zh"
    ) -> List[Dict[str, Any]]:
        """Build messages for student with appropriate system prompt."""
        student_messages = [{"role": "system", "content": student_system}]

        # Convert conversation to student's perspective
        for msg in messages:
            if msg["role"] == "system":
                continue
            elif msg["role"] == "user":
                # Original user question or student's previous response marker
                if msg["content"].startswith("[学生]:") or msg["content"].startswith("[Student]:"):
                    continue
                student_messages.append(msg)
            elif msg["role"] == "assistant":
                # Teacher's guidance becomes user message for student
                prefix = "[老师]: " if language == "zh" else "[Teacher]: "
                student_messages.append({"role": "user", "content": prefix + msg["content"]})

        return student_messages

    def _compute_reward(self, response: str, ground_truth: str) -> float:
        """Compute reward based on student's answer correctness."""
        return gsm8k.compute_score(
            response,
            ground_truth,
            method="strict",
            format_score=0.0,
            score=1.0,
        )

    def _build_output(self, agent_data: TeacherStudentData) -> AgentLoopOutput:
        """Build the final AgentLoopOutput."""
        # The prompt is the initial prompt before any generation
        # The response is everything generated after the initial prompt
        prompt_ids = agent_data.initial_prompt_ids
        
        if len(agent_data.response_mask) > 0:
            response_ids = agent_data.prompt_ids[len(agent_data.initial_prompt_ids):]
        else:
            response_ids = []
        
        # Ensure response_mask matches response_ids length
        response_mask = agent_data.response_mask[:len(response_ids)] if agent_data.response_mask else []
        response_logprobs = agent_data.response_logprobs[:len(response_ids)] if agent_data.response_logprobs else None

        # Truncate to max response length
        response_ids = response_ids[:self.response_length]
        response_mask = response_mask[:self.response_length]
        if response_logprobs:
            response_logprobs = response_logprobs[:self.response_length]

        output = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs,
            reward_score=agent_data.final_reward,
            num_turns=agent_data.total_turns, # 真实的交互轮数为 (total_turns + 1) // 2
            metrics=AgentLoopMetrics(
                generate_sequences=agent_data.metrics.get("teacher_generate", 0.0) + 
                                   agent_data.metrics.get("student_generate", 0.0),
                tool_calls=0.0,
            ),
            extra_fields={
                "teacher_turns": agent_data.teacher_turns,
                "student_turns": agent_data.student_turns,
                "turn_rewards": agent_data.turn_rewards,
                "student_last_response": agent_data.student_last_response,
                "conversation_history": agent_data.history,
                **agent_data.extra_fields,
            },
        )
        return output
