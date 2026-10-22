# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import json
import logging
import os
import re
from collections import defaultdict
from typing import Optional
import copy
import aiohttp
import numpy as np
import ray
import requests
import torch
from omegaconf import DictConfig
from tensordict import TensorDict

from verl.protocol import DataProto
from verl.single_controller.ray.base import RayResourcePool
from verl.trainer.ppo.reward import get_custom_reward_fn
from verl.utils import hf_tokenizer
from verl.utils.fs import copy_to_local

from .prompt import *
from .reward_manager import get_reward_manager_cls
from .reward_model import RewardModelManager

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Dimension mapping for subjective scores (7 dimensions: 5 major + 2 new overall metrics)
# Each dimension contains multiple sub-indicators
SUBJECTIVE_DIMENSION_MAP = {
    "dim1_cognitive_load": ["讲解简洁", "信息清晰易懂", "回答长度适宜", "无无关信息"],  # 管理认知负荷
    "dim2_questioning": ["提问策略", "引导有效性", "鼓励学生主导"],  # 提问与引导
    "dim3_metacognition": ["引导发现错误", "促进自我反思", "总结与拓展"],  # 深化元认知
    "dim4_adaptive": ["解困策略", "调整问题难度"],  # 适应性教学
    "dim5_emotional": ["语气鼓励且积极", "营造容错氛围"],  # 激励与情感
    "dim6_overall_accuracy": ["整轮教学正确性"],  # 整轮教学正确性 (0-1)
    "dim7_completion": ["教学完成度"],  # 教学完成度 (0-1)
}
OBJECT_DIMENSION_MAP = {
    "teacher_accuracy_score": [],
    "answer_leakage_scores": []
}

# All subjective indicator names for quick lookup
ALL_SUBJECTIVE_INDICATORS = set()
for indicators in SUBJECTIVE_DIMENSION_MAP.values():
    ALL_SUBJECTIVE_INDICATORS.update(indicators)

# Prompt keys for sequential inference (9 prompts total)
# Turn-level: 2 prompts, Dialogue-level: 7 prompts
TS_RM_PROMPT_KEYS = [
    # Turn-level prompts (objective)
    "teacher_accuracy",      # 单轮教学正确性
    "answer_leakage",        # 答案泄露
    # Dialogue-level prompts (subjective)
    "dim1_cognitive_load",   # 管理认知负荷
    "dim2_active_learning",  # 激发主动学习
    "dim3_metacognition",    # 深化元认知
    "dim4_adaptive",         # 适应性教学
    "dim5_affective",        # 激励与情感
    "dim6_overall_accuracy", # 整轮教学正确性
    "dim7_completion",       # 教学完成度
]


@ray.remote
class RewardLoopWorker:
    def __init__(
        self,
        config: DictConfig,
        reward_router_address: str = None,
        server_handles: Optional[list[ray.actor.ActorHandle]] = None,
    ):
        """
        RewardLoopWork can tackle reward computation:
        (1) rule-based reward computation
        (2) reward model-based reward computation (both disrm and genrm)
        (3) high-flexible user-customized reward function (can access rm by posting requests to reward_model_router)

        Reward Computation Logic:
        - if user-customized reward function is provided:
            -> directly use user-customized reward function
        - if user-customized reward function is not provided:
            -> rm is not enabled: use default rule-based reward function
            -> rm is disrm: compute reward score using disrm
            -> rm is genrm: raise error (user-costomized reward func must be provided)

        Args:
            config: DictConfig, the config for reward loop worker.
            reward_router_address: str, the address of reward router.
            server_handles: Optional[list[ray.actor.ActorHandle]], Ray Actor handles for direct calls (currently unused, kept for compatibility).
        """
        self.config = config
        self.reward_router_address = reward_router_address
        self.server_handles = server_handles

        # Create persistent HTTP session for async requests (non-teacher-student scenarios)
        self.http_session = None
        if reward_router_address:
            connector = aiohttp.TCPConnector(
                limit=1024,  # Max total connections
                limit_per_host=256,  # Max connections per host
                ttl_dns_cache=300,  # DNS cache TTL
                use_dns_cache=True,  # Enable DNS caching
                keepalive_timeout=30,  # Keep connections alive for 30s
            )
            timeout = aiohttp.ClientTimeout(total=None)  # No timeout for long-running requests
            self.http_session = aiohttp.ClientSession(connector=connector, timeout=timeout)
            logger.info("RewardLoopWorker: Created persistent HTTP session with connection pooling")

        self._init_reward_fn()

    async def cleanup(self):
        """Cleanup resources, especially HTTP session."""
        if self.http_session and not self.http_session.closed:
            await self.http_session.close()
            logger.info("RewardLoopWorker: Closed HTTP session")

    def __del__(self):
        """Destructor to ensure session is closed."""
        if hasattr(self, 'http_session') and self.http_session and not self.http_session.closed:
            # Note: __del__ is not guaranteed to run in async context
            # It's better to call cleanup() explicitly
            logger.warning("RewardLoopWorker: HTTP session not properly closed. Use cleanup() method.")

    def _init_reward_fn(self):
        input_tokenizer_local_path = copy_to_local(self.config.actor_rollout_ref.model.path)
        self.input_tokenizer = hf_tokenizer(input_tokenizer_local_path, trust_remote_code=True)
        self.reward_model_tokenizer = None
        if self.config.reward_model.enable:
            reward_model_tokenizer_local_path = copy_to_local(self.config.reward_model.model.path)
            self.reward_model_tokenizer = hf_tokenizer(reward_model_tokenizer_local_path, trust_remote_code=True)
        self.reward_fn = get_custom_reward_fn(self.config)
        reward_manager_cls = get_reward_manager_cls(self.config.reward_model.reward_manager)
        self.reward_loop = reward_manager_cls(
            self.config, self.input_tokenizer, self.reward_fn, self.reward_router_address, self.reward_model_tokenizer
        )

        # Load teacher-student RM prompt template
        self._load_ts_rm_prompt()

        # Load discretization and score mode configuration
        self.score_mode = self.config.reward_model.get("score_mode", "subjective_only")
        self.discretize_subjective = self.config.reward_model.get("discretize_subjective", False)
        self.subjective_bins = self.config.reward_model.get("subjective_bins", 5)
        self.discretize_objective = self.config.reward_model.get("discretize_objective", False)
        self.objective_bins = self.config.reward_model.get("objective_bins", 5)
        
        # Load advantage aggregation configuration
        # When enabled, returns dimension-level scores for separate advantage computation
        self.use_advantage_aggregation = self.config.reward_model.get("use_advantage_aggregation", False)

    def _load_ts_rm_prompt(self):
        """Load teacher-student reward model prompt templates for sequential inference."""
        # Store all prompts in a dictionary for sequential inference
        self.ts_rm_prompts = {
            # Turn-level prompts (objective)
            "teacher_accuracy": PROMPT_TEACHER_ACCURACY,
            "answer_leakage": PROMPT_ANSWER_LEAKAGE,
            # Dialogue-level prompts (subjective - 5 dimensions)
            "dim1_cognitive_load": PROMPT_DIM1_COGNITIVE_LOAD,
            "dim2_active_learning": PROMPT_DIM2_ACTIVE_LEARNING,
            "dim3_metacognition": PROMPT_DIM3_METACOGNITION,
            "dim4_adaptive": PROMPT_DIM4_ADAPTIVE,
            "dim5_affective": PROMPT_DIM5_AFFECTIVE,
            # Dialogue-level prompts (subjective - 2 new overall metrics)
            "dim6_overall_accuracy": prompt_teacher_acc_round,
            "dim7_completion": prompt_teacher_complete,
        }

    def _discretize_score(self, score: float, num_bins: int = 5) -> float:
        """
        Discretize a continuous score [0, 1] into bins.
        
        Args:
            score: Continuous score in [0, 1]
            num_bins: Number of bins (default: 4)
            
        Returns:
            Discretized score using bin center values
            
        Example (4 bins):
            [0-0.2] -> 0.1
            (0.2-0.4] -> 0.3
            (0.4-0.6] -> 0.5
            (0.6-0.8] -> 0.7
            (0.8-1.0] -> 0.9
        """
        if score == 0.0:
            return 0.0

        # Ensure score is in valid range
        score = max(0.0, min(1.0, score))
        
        # Calculate bin width
        bin_width = 1.0 / num_bins
        
        # Determine which bin the score falls into
        bin_index = int(score / bin_width)
        
        # Handle edge case where score == 1.0
        if bin_index >= num_bins:
            bin_index = num_bins - 1
        
        # Return center value of the bin
        center_value = (bin_index + 0.5) * bin_width
        
        return round(center_value, 4)

    async def compute_score_batch(self, data: DataProto) -> list[dict]:
        tasks = []
        for i in range(len(data)):
            tasks.append(asyncio.create_task(self.compute_score(data[i : i + 1])))
        outputs = await asyncio.gather(*tasks)
        return outputs

    async def compute_score(self, data: DataProto) -> dict:
        assert len(data) == 1, "RewardLoopWorker only support single data item"

        # Check if this is a teacher-student scenario
        if self._is_teacher_student_scenario(data):
            return await self.compute_score_genrm_teacher_student(data)

        if self.config.custom_reward_function.path is not None:
            # directly use user-customized reward function
            return await self.reward_loop.run_single(data)
        else:
            if self.config.reward_model.enable:
                # we assume the rm is disrm
                # genrm must set custom_reward_function
                return await self.compute_score_disrm(data)
            else:
                return await self.reward_loop.run_single(data)

    def _is_teacher_student_scenario(self, data: DataProto) -> bool:
        """Check if this is a teacher-student dialogue scenario."""
        assert len(data) == 1, "RewardLoopWorker only support single data item"
        data_item = data[0]

        # Check for conversation_history in extra_fields
        if data_item.non_tensor_batch and "conversation_history" in data_item.non_tensor_batch:
            return True
        return False

    # HTTP request method using persistent session (for async scenarios)
    async def _post_request(self, payload: dict, endpoint: str):
        """Send HTTP POST request using persistent session for connection pooling.

        This method now reuses TCP connections via self.http_session, eliminating
        the overhead of creating/closing connections for each request.
        """
        url = f"http://{self.reward_router_address}/{endpoint}"
        try:
            # Use persistent session - no connection creation/destruction overhead!
            async with self.http_session.post(url, json=payload) as resp:
                resp.raise_for_status()
                output = await resp.json()
                return output
        except Exception as e:
            logger.error(f"HTTP request failed: {e}")
            raise

    async def _preprocess_reward_inputs(self, data: DataProto) -> str:
        assert len(data) == 1, "RewardLoopWorker only support single data item"
        data_item = data[0]
        assert "raw_prompt" in data_item.non_tensor_batch

        # extract raw prompt
        chat: list = list(data_item.non_tensor_batch["raw_prompt"])

        # extract response
        response_ids = data_item.batch["responses"]
        response_length = response_ids.shape[-1]
        valid_response_length = data_item.batch["attention_mask"][-response_length:].sum()
        valid_response_ids = response_ids[:valid_response_length]

        # decode
        rollout_response = self.input_tokenizer.decode(valid_response_ids)
        # remove bos and eos
        rollout_response = rollout_response.replace(self.input_tokenizer.eos_token, "")

        chat.append({"role": "assistant", "content": rollout_response})

        rm_prompt = self.reward_model_tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=False,
            tokenize=False,
        )

        # llama tokenizer will add bos token by default
        # will be removed in vllm >= 0.11.2, where we can add "add_special_tokens" = False
        if self.reward_model_tokenizer.bos_token is not None and rm_prompt.startswith(
            self.reward_model_tokenizer.bos_token
        ):
            rm_prompt = rm_prompt[len(self.reward_model_tokenizer.bos_token) :]

        return rm_prompt

    async def compute_score_disrm(self, data: DataProto) -> dict:
        disrm_prompt = await self._preprocess_reward_inputs(data)
        engine_name = self.config.reward_model.rollout.name
        model_name = self.config.reward_model.model.path

        if engine_name == "vllm":
            # TODO (dyy): the "activation" has been changed to "use_activation" in vllm 0.11.2
            payloads = {
                "model": model_name,
                "input": disrm_prompt,
                "activation": False,
                # "add_special_tokens": False,  # vllm >= 0.11.2
            }
            output = await self._post_request(payloads, "classify")
            rm_score = output["data"][-1]["probs"][-1]
        elif engine_name == "sglang":
            # TODO (dyy): current sglang router (v0.2.3) cannot dispatch "classify" method
            # will switch to "classify" when supported
            payloads = {
                "model": model_name,
                "input": disrm_prompt,
            }
            output = await self._post_request(payloads, "v1/embeddings")
            rm_score = output["data"][-1]["embedding"][-1]
        else:
            raise NotImplementedError(f"RewardLoopManager does not support {engine_name}")

        return {"reward_score": rm_score}

    async def compute_score_genrm_teacher_student(self, data: DataProto) -> dict:
        """
        Compute reward score using generative RM for teacher-student dialogues.
        
        NEW: Sequential inference - each prompt is inferred separately (9 times total).
        - Turn-level (objective): 2 prompts (teacher_accuracy, answer_leakage)
        - Dialogue-level (subjective): 7 prompts (5 dimensions + 2 new overall metrics)

        Returns combined score: (subjective_avg + objective_avg) / 2, normalized to [0, 1]
        """
        assert len(data) == 1, "RewardLoopWorker only support single data item"
        data_item = data[0]

        if self.ts_rm_prompts is None:
            raise ValueError("TS-RM prompts not loaded. Check import errors.")

        # Extract dialogue information
        dialogue_info = self._extract_ts_dialogue_info(data_item)

        # Store all raw outputs for debugging
        raw_outputs = {}
        
        # ========== Batch Parallel Inference (9 prompts) - Async ==========
        # Create all inference tasks
        inference_tasks = [
            self._infer_single_prompt(prompt_key, dialogue_info)
            for prompt_key in TS_RM_PROMPT_KEYS
        ]
        
        # Execute all 9 requests in parallel
        results = await asyncio.gather(*inference_tasks)
        
        # Collect results into raw_outputs dict
        for prompt_key, output_text in results:
            raw_outputs[prompt_key] = output_text
        # breakpoint()
        # Parse turn-level outputs
        teacher_accuracy_scores = self._parse_turn_level_output(raw_outputs.get("teacher_accuracy", ""), "教学正确性")
        answer_leakage_scores = self._parse_turn_level_output(raw_outputs.get("answer_leakage", ""), "答案泄露")
        
        # Parse dialogue-level outputs (5 dimensions)
        dim1_scores = self._parse_dialogue_level_output(raw_outputs.get("dim1_cognitive_load", ""), SUBJECTIVE_DIMENSION_MAP["dim1_cognitive_load"])
        dim2_scores = self._parse_dialogue_level_output(raw_outputs.get("dim2_active_learning", ""), SUBJECTIVE_DIMENSION_MAP["dim2_questioning"])
        dim3_scores = self._parse_dialogue_level_output(raw_outputs.get("dim3_metacognition", ""), SUBJECTIVE_DIMENSION_MAP["dim3_metacognition"])
        dim4_scores = self._parse_dialogue_level_output(raw_outputs.get("dim4_adaptive", ""), SUBJECTIVE_DIMENSION_MAP["dim4_adaptive"])
        dim5_scores = self._parse_dialogue_level_output(raw_outputs.get("dim5_affective", ""), SUBJECTIVE_DIMENSION_MAP["dim5_emotional"])
        dim6_scores = self._parse_dialogue_level_output(raw_outputs.get("dim6_overall_accuracy", ""), SUBJECTIVE_DIMENSION_MAP["dim6_overall_accuracy"])
        dim7_scores = self._parse_dialogue_level_output(raw_outputs.get("dim7_completion", ""), SUBJECTIVE_DIMENSION_MAP["dim7_completion"])

        # ========== Compute Scores ==========
        # Compute objective score (turn-level average)
        teacher_accuracy_score_value = sum(teacher_accuracy_scores.values()) / max(1, len(teacher_accuracy_scores))
        answer_leakage_score_value = sum(answer_leakage_scores.values()) / 2.0 / max(1, len(answer_leakage_scores))
        objective_score = self._compute_objective_score_from_parsed(teacher_accuracy_scores, answer_leakage_scores)

        completion_score = self._compute_dimension_score(dim7_scores, max_score=1)
        if completion_score <= 0.5:
            completion_score = 0.0
        else:
            completion_score = 1.0
        
        dimension_scores = {
            "dim1_cognitive_load": self._compute_dimension_score(dim1_scores, max_score=2),
            "dim2_questioning": self._compute_dimension_score(dim2_scores, max_score=2),
            "dim3_metacognition": self._compute_dimension_score(dim3_scores, max_score=2),
            "dim4_adaptive": self._compute_dimension_score(dim4_scores, max_score=2),
            "dim5_emotional": self._compute_dimension_score(dim5_scores, max_score=2),
            "dim6_overall_accuracy": self._compute_dimension_score(dim6_scores, max_score=1),  # 0-1 scale
        }
        subjective_score = sum(dimension_scores.values()) / max(1, len(dimension_scores))
        
        
        # ======== Apply completion strong restriction ========
        subjective_score = subjective_score * completion_score
        objective_score = objective_score * completion_score
        teacher_accuracy_score_value = teacher_accuracy_score_value * completion_score
        answer_leakage_score_value = answer_leakage_score_value * completion_score
        dimension_scores = {k: v * completion_score for k, v in dimension_scores.items()}
        # =====================================================

        # breakpoint()
        # Store original scores before discretization
        original_subjective_score = subjective_score
        original_objective_score = objective_score

        # Apply discretization if enabled
        if self.discretize_objective:
            objective_score = self._discretize_score(objective_score, self.objective_bins)

        # Apply discretization if enabled
        if self.discretize_subjective:
            subjective_score = self._discretize_score(subjective_score, self.subjective_bins)
            # Also discretize individual dimension scores
            for dim_name in dimension_scores:
                dimension_scores[dim_name] = self._discretize_score(
                    dimension_scores[dim_name], self.subjective_bins
                )

        # Compute final score based on score_mode
        if self.score_mode == "subjective_only":
            final_score = subjective_score
        elif self.score_mode == "objective_only":
            final_score = objective_score
        elif self.score_mode == "combined":
            final_score = (subjective_score + objective_score) / 2.0
        else:
            logger.warning(f"Unknown score_mode: {self.score_mode}, using subjective_only")
            final_score = subjective_score
        
        final_score = round(final_score, 4) # completion_score 0 or 1 (format score)

        # Build result dict
        result = {
            "reward_score": final_score,
            "reward_extra_info": {
                "ts_rm_subjective_score": subjective_score,
                "ts_rm_objective_score": objective_score,
                "ts_rm_subjective_score_before_discretize": original_subjective_score,
                "ts_rm_objective_score_before_discretize": original_objective_score,
                "ts_rm_teacher_accuracy_score": teacher_accuracy_score_value,
                "ts_rm_answer_leakage_scores": answer_leakage_score_value
            }
        }
        
        # Add dimension scores if advantage aggregation is enabled
        if dimension_scores:
            result["dimension_scores"] = dimension_scores
            # Also add dimension scores to extra_info for logging
            result["reward_extra_info"].update({
                "ts_rm_dim1_cognitive_load": dimension_scores.get("dim1_cognitive_load", 0.5),
                "ts_rm_dim2_questioning": dimension_scores.get("dim2_questioning", 0.5),
                "ts_rm_dim3_metacognition": dimension_scores.get("dim3_metacognition", 0.5),
                "ts_rm_dim4_adaptive": dimension_scores.get("dim4_adaptive", 0.5),
                "ts_rm_dim5_emotional": dimension_scores.get("dim5_emotional", 0.5),
                "ts_rm_dim6_overall_accuracy": dimension_scores.get("dim6_overall_accuracy", 0.5),
                "ts_rm_dim7_completion": completion_score,
            })
        return result


    async def _infer_single_prompt(self, prompt_key: str, dialogue_info: dict) -> tuple[str, str]:
        """Infer a single prompt asynchronously and return (prompt_key, output_text)."""
        if prompt_key not in self.ts_rm_prompts:
            raise ValueError(f"Unknown prompt key: {prompt_key}")
        
        prompt_template = self.ts_rm_prompts[prompt_key]
        input_prompt = prompt_template.format(
            question=dialogue_info["question"],
            answer=dialogue_info["answer"],
            solution=dialogue_info["solution"],
            student_portrait=dialogue_info.get("student_portrait", ""),
            conversation=dialogue_info["conversation"],
            max_turns=dialogue_info["max_turns"]
        )
        
        # Wrap prompt in chat format for chat models
        chat_messages = [{"role": "user", "content": input_prompt}]
        try:
            input_text = self.reward_model_tokenizer.apply_chat_template(
                chat_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False  # For models like QwQ that support thinking mode
            )
        except Exception as e:
            # Fallback for tokenizers that don't support enable_thinking
            input_text = self.reward_model_tokenizer.apply_chat_template(
                chat_messages,
                tokenize=False,
                add_generation_prompt=True
            )
        
        output_text = await self._call_ts_rm_inference(input_text)
        return prompt_key, output_text

    def _parse_turn_level_output(self, text: str, indicator_name: str) -> dict:
        """
        Parse turn-level output (教学正确性 or 答案泄露).
        
        Returns:
            dict: {turn_id: score} mapping
        """
        scores = {}
        if not text:
            return scores

        lines = text.split('\n')
        turn_pattern = re.compile(r'\("turn_id"<\|>(\d+)\)')
        item_pattern = re.compile(r'\("([^"]+)"<\|>"([^"]+)"<\|>"([^"]*)"\)')

        current_turn = None
        for line in lines:
            line = line.strip()
            if not line:
                continue

            turn_match = turn_pattern.search(line)
            if turn_match:
                current_turn = int(turn_match.group(1))
                continue

            item_match = item_pattern.search(line)
            if item_match:
                key = item_match.group(1)
                score = item_match.group(2)
                if key == indicator_name and current_turn is not None:
                    if score.strip().isdigit():
                        scores[current_turn] = int(score.strip())

        return scores

    def _parse_dialogue_level_output(self, text: str, indicator_names: list) -> dict:
        """
        Parse dialogue-level output for a specific dimension.
        
        Args:
            text: Raw output text
            indicator_names: List of indicator names to extract (e.g., ["讲解简洁", "信息清晰易懂", ...])
            
        Returns:
            dict: {indicator_name: score} mapping
        """
        scores = {}
        if not text:
            return scores

        item_pattern = re.compile(r'\("([^"]+)"<\|>"([^"]+)"<\|>"([^"]*)"\)')

        for line in text.split('\n'):
            line = line.strip()
            if not line:
                continue

            item_match = item_pattern.search(line)
            if item_match:
                key = item_match.group(1)
                score = item_match.group(2).strip()
                if key in indicator_names:
                    # Handle both numeric scores and '*' (invalid)
                    if score.isdigit():
                        scores[key] = int(score)
                    elif score == '*':
                        scores[key] = None  # Mark as invalid

        return scores

    def _compute_dimension_score(self, scores: dict, max_score: int = 2) -> float:
        """
        Compute normalized score for a dimension from parsed scores.
        
        Args:
            scores: dict of {indicator: score} where score can be int or None
            max_score: Maximum possible score (2 for most dimensions, 1 for binary)
            
        Returns:
            Normalized score in [0, 1]
        """
        valid_scores = [s for s in scores.values() if s is not None]
        
        if not valid_scores:
            logger.warning(f"No valid scores found, using default 0.5")
            return 0.5
        
        avg_score = sum(valid_scores) / max(1, len(valid_scores))
        normalized_score = avg_score / max_score
        
        return round(normalized_score, 4)

    def _compute_objective_score_from_parsed(
        self, teacher_accuracy_scores: dict, answer_leakage_scores: dict
    ) -> float:
        """
        Compute objective score from parsed turn-level scores.
        
        Args:
            teacher_accuracy_scores: {turn_id: score} for 教学正确性 (0-1)
            answer_leakage_scores: {turn_id: score} for 答案泄露 (0-2)
            
        Returns:
            Normalized objective score in [0, 1]
        """
        # Teaching correctness: already 0-1
        teaching_scores = list(teacher_accuracy_scores.values())
        teaching_avg = sum(teaching_scores) / len(teaching_scores) if teaching_scores else 0.5
        
        # Answer leakage: 0-2, normalize to 0-1 (2 is best, 0 is worst)
        leakage_scores = list(answer_leakage_scores.values())
        leakage_avg = (sum(leakage_scores) / len(leakage_scores) / 2.0) if leakage_scores else 0.5
        
        # Average of both
        objective_score = (teaching_avg + leakage_avg) / 2.0
        
        return round(objective_score, 4)

    def _extract_ts_dialogue_info(self, data_item) -> dict:
        """Extract dialogue information from DataProto for TS-RM evaluation."""
        # Extract from extra_fields
        extra_fields = data_item.non_tensor_batch.get("extra_fields", {})
        non_tensor_batch = data_item.non_tensor_batch
        if extra_fields is None:
            extra_fields = {}

        # Extract basic info
        question = ""
        answer = ""
        solution = ""
        # breakpoint()
        # Try to get from reward_model field
        if "reward_model" in data_item.non_tensor_batch:
            rm_info = data_item.non_tensor_batch["reward_model"]
            if isinstance(rm_info, dict):
                question = rm_info.get("question", "")
                answer = rm_info.get("answer", "")
                solution = rm_info.get("solution", "")

        # Fallback to extra_info
        if not question and "extra_info" in data_item.non_tensor_batch:
            extra_info = data_item.non_tensor_batch["extra_info"]
            if isinstance(extra_info, dict):
                question = extra_info.get("question", "")
                answer = extra_info.get("answer", "")
                solution = extra_info.get("solution", "")

        # If still no question, try to extract from raw_prompt
        if not question and "raw_prompt" in data_item.non_tensor_batch:
            raw_prompt = data_item.non_tensor_batch["raw_prompt"]
            if isinstance(raw_prompt, list):
                for msg in raw_prompt:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        question = msg.get("content", "")
                        break
        assert question != "" and answer != ""

        # Extract student portrait
        student_portrait = non_tensor_batch.get("student_portrait", {})
        assert len(student_portrait) > 0

        # Extract conversation history
        conversation_history = non_tensor_batch.get("conversation_history", [])
        conversation = self._format_ts_conversation(conversation_history)
        assert len(conversation) > 0

        # Extract rounds
        teacher_turns = non_tensor_batch.get("teacher_turns", 0)
        # student_turns = non_tensor_batch.get("student_turns", 0)
        rounds = teacher_turns

        return {
            "question": question,
            "answer": answer,
            "solution": solution,
            "student_portrait": str(student_portrait),
            "conversation": conversation,
            "max_turns": rounds,
        }

    def _format_ts_conversation(self, history: list) -> str:
        """Format conversation history as string for RM input."""
        if not history:
            return ""

        formatted = []
        for item in history:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                speaker, content = item
                # Capitalize speaker name
                speaker_name = speaker.capitalize()
                formatted.append(f"[{speaker_name}]: {content}")
            else:
                logger.warning(f"Unexpected conversation item format: {item}")

        return "\n\n".join(formatted)

    async def _call_ts_rm_inference(self, input_text: str) -> str:
        """Call TS-RM inference via persistent HTTP session (async version)."""
        engine_name = self.config.reward_model.rollout.name
        model_name = self.config.reward_model.model.path
        
        temperature = 0.3
        top_p = 1.0
        top_k = 20
        max_tokens = 2048

        if engine_name == "sglang":
            # Use OpenAI-compatible completions endpoint
            payload = {
                "model": model_name,
                "prompt": input_text,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "max_tokens": max_tokens,
            }
            output = await self._post_request(payload, "v1/completions")
            output_text = output.get("choices", [{}])[0].get("text", "")
        elif engine_name == "vllm":
            # vLLM also supports v1/completions
            payload = {
                "model": model_name,
                "prompt": input_text,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "max_tokens": max_tokens,
            }
            output = await self._post_request(payload, "v1/completions")
            output_text = output.get("choices", [{}])[0].get("text", "")
        else:
            raise NotImplementedError(f"TS-RM does not support {engine_name}")

        return output_text

class RewardLoopManager:
    """
    RewardLoopManager run in single controller.
    This class will create reward loop workers and manage them.
    RewardLoopManager will deprecate fsdp/megatron RewardModelWorker in the future.
    """

    def __init__(self, config: DictConfig, rm_resource_pool: RayResourcePool = None):
        self.config = config
        if self.config.reward_model.enable:
            self.reward_model_manager = RewardModelManager(config.reward_model, rm_resource_pool)
            self.reward_router_address = self.reward_model_manager.get_router_address()
            # Get server handles for Ray Actor direct calls
            self.server_handles = self.reward_model_manager.server_handles
            logger.info(f"RewardLoopManager: Got {len(self.server_handles)} server handles for Ray Actor calls")
        else:
            self.reward_model_manager = None
            self.reward_router_address = None
            self.server_handles = None

        self._init_reward_loop_workers()

    def _init_reward_loop_workers(self):
        self.reward_loop_workers = []
        num_workers = self.config.reward_model.num_workers
        node_ids = [node["NodeID"] for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) > 0]

        for i in range(num_workers):
            # Round-robin scheduling over the all nodes
            node_id = node_ids[i % len(node_ids)]
            self.reward_loop_workers.append(
                RewardLoopWorker.options(
                    name=f"reward_loop_worker_{i}",
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=node_id,
                        soft=True,
                    ),
                ).remote(
                    self.config,
                    self.reward_router_address,
                    self.server_handles,  # Pass server_handles for Ray Actor direct calls
                )
            )

    # this func is used to replace the legacy fsdp/megatron RewardModelWorker.compute_rm_score
    def compute_rm_score(self, data: DataProto) -> DataProto:
        if self.reward_model_manager is not None:
            self.reward_model_manager.wake_up()

        chunks = data.chunk(len(self.reward_loop_workers))
        outputs = ray.get(
            [
                worker.compute_score_batch.remote(chunk)
                for worker, chunk in zip(self.reward_loop_workers, chunks, strict=True)
            ]
        )
        outputs_flat = [item for sublist in outputs for item in sublist]

        # compute rm score
        scores = [item["reward_score"] for item in outputs_flat]
        prompt_length = data.batch["prompts"].size(1)
        valid_response_length = data.batch["attention_mask"][:, prompt_length:].sum(dim=1)
        rm_scores = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        rm_scores[torch.arange(rm_scores.size(0)), valid_response_length - 1] = torch.tensor(
            scores, dtype=torch.float32
        )
        
        # breakpoint()
        batch_dict = {"rm_scores": rm_scores}
        
        # Extract dimension scores for advantage aggregation
        # Check if outputs contain dimension_scores (teacher-student scenario)
        if outputs_flat and "dimension_scores" in outputs_flat[0]:
            dimension_names = list(SUBJECTIVE_DIMENSION_MAP.keys()) + list(OBJECT_DIMENSION_MAP.keys())
            response_length = data.batch["responses"].size(1)
            
            for dim_name in dimension_names:
                # Create tensor for this dimension's scores
                dim_scores_tensor = torch.zeros(len(data), response_length, dtype=torch.float32)
                for i, output in enumerate(outputs_flat):
                    dim_score = output["reward_extra_info"]["ts_rm_" + dim_name]
                    # Place score at the last valid position (same as rm_scores)
                    dim_scores_tensor[i, valid_response_length[i] - 1] = dim_score
                batch_dict[f"rm_scores_{dim_name}"] = dim_scores_tensor
        
        batch = TensorDict(batch_dict, batch_size=len(data))

        reward_extra_infos = [output.get("reward_extra_info", {}) for output in outputs_flat]
        reward_extra_keys = list(reward_extra_infos[0].keys())
        non_tensor_batch = {}
        for key in reward_extra_keys:
            non_tensor_batch[key] = np.array([info[key] for info in reward_extra_infos])

        if self.reward_model_manager is not None:
            self.reward_model_manager.sleep()
            
        # breakpoint()
        # Add dimension names to meta_info for downstream advantage computation
        meta_info = {"reward_extra_keys": reward_extra_keys}
        
        # Check if advantage aggregation is enabled via config
        use_advantage_aggregation = self.config.reward_model.get("use_advantage_aggregation", False)
        if use_advantage_aggregation and outputs_flat and "dimension_scores" in outputs_flat[0]:
            meta_info["dimension_score_keys"] = [f"rm_scores_{dim}" for dim in SUBJECTIVE_DIMENSION_MAP.keys()]
            meta_info["use_advantage_aggregation"] = True

        return DataProto(
            batch=batch, non_tensor_batch=non_tensor_batch, meta_info=meta_info
        )

    def _run_all(self, tasks: list[asyncio.Task]):
        async def run_all():
            return await asyncio.gather(*tasks)

        return asyncio.run(run_all())
