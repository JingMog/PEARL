from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Any, Optional, DefaultDict
import random
from copy import deepcopy
import networkx as nx
import numpy as np
from collections import defaultdict, Counter


from utils import *



class StudentAgent():
    def __init__(self, llm: VLLMClient, simulator_type: str = "cogsim", language = "zh"):
        if language == "zh":
            import prompt as prompt
        else:
            import prompt_en as prompt
        self.language = language
        self.prompt = prompt
        
        
        self.name = "student"
        self.study_phase = ""
        self.system_prompt = None
        # self.student_portrait = self.generate_student_portrait() # 随机生成用户画像, 并更新system_prompt
        self.student_portrait = None

        self.llm = llm
        self.simulator: StuSimulator = None
        
        self.student_simulator_type = simulator_type        
        self.student_simulator_info = [] # 记录Student Simulator相关的信息, 包括知识网络, 用户画像, 行为预测等信息

    def sample_uniform_sum(self, n):
        """
        采样一个长度为 n 的向量，每个值∈{1,2,3}，
        确保总和在 [n, 3n] 上均匀分布。
        """
        S = random.randint(n, 3 * n)
        maxS = 3 * n
        dp = [[0] * (maxS + 1) for _ in range(n + 1)]
        dp[0][0] = 1
        for i in range(1, n + 1):
            for s in range(i, 3 * i + 1):
                dp[i][s] = (
                    (dp[i-1][s-1] if s-1 >= 0 else 0) +
                    (dp[i-1][s-2] if s-2 >= 0 else 0) +
                    (dp[i-1][s-3] if s-3 >= 0 else 0)
                )

        x = [0] * n
        remaining = S
        for i in range(n, 0, -1):
            ways = []
            for v in (1, 2, 3):
                prev = remaining - v
                ways.append(dp[i-1][prev] if 0 <= prev <= 3*(i-1) else 0)
            total = sum(ways)
            r = random.randrange(total)
            acc = 0
            for v, w in zip((1, 2, 3), ways):
                acc += w
                if r < acc:
                    chosen = v
                    break
            x[i-1] = chosen
            remaining -= chosen
        return x


    def generate_student_portrait(self, study_phase, args):
        student_portrait = {}

        if self.language == "zh":
            # traits = ["积极程度", "学习毅力", "理解能力", "表达能力", "注意力"]
            # mapping = {1: "低", 2: "中", 3: "高"}
            portrait_config = {
                "积极程度": {"低": 1, "中": 1, "高": 1},
                "学习毅力": {"低": 1, "中": 1, "高": 1},
                "理解能力": {"低": 1, "中": 1, "高": 1},
                "表达能力": {"低": 1, "中": 1, "高": 1},
                "注意力":   {"低": 1, "中": 1, "高": 1},
            }
        else:
            # "Activeness", "Perseverance", "Comprehension", "Expression", "Attention"
            portrait_config = {
                "Activeness": {"Low": 1, "Medium": 1, "High": 1},
                "Perseverance": {"Low": 1, "Medium": 1, "High": 1},
                "Comprehension": {"Low": 1, "Medium": 1, "High": 1},
                "Expression": {"Low": 1, "Medium": 1, "High": 1},
                "Attention": {"Low": 1, "Medium": 1, "High": 1},
            }

        for item, choices in portrait_config.items():
            values = list(choices.keys())
            weights = list(choices.values())
            student_portrait[item] = random.choices(values, weights=weights, k=1)[0]
        

        self.study_phase = study_phase
        if args.simulator_type == "simplesim":
            self.system_prompt = self.prompt.student_prompt['simplesim_system_prompt'].format(
                study_phase = self.study_phase
            )
        else:
            self.system_prompt = self.prompt.student_prompt['system_prompt'].format(
                study_phase = self.study_phase,
                student_portrait = student_portrait
            )
        
        return student_portrait
        
        # case
        # {
        #     "积极程度": "中", # 低, 中, 高
        #     "学习毅力": "低", # 低, 中, 高
        #     "情绪状态": "疲惫", # 积极, 中性, 焦虑, 疲惫, 沮丧, 兴奋
        #     "理解能力": "低", # 低, 中, 高
        #     "表达能力": "高", # 低, 中, 高
        #     "注意力": "中", # # 低, 中, 高
        # }

        # if self.language == "zh":
        #     traits = ["积极程度", "毅力", "理解能力", "表达能力", "注意力"]
        #     mapping = {1: "低", 2: "中", 3: "高"}
        # else:
        #     traits = ["Activeness", "Perseverance", "Comprehension", "Expression", "Attention"]
        #     mapping = {1: "Low", 2: "Medium", 3: "High"}
        
        # # 均匀分布采样
        # levels = self.sample_uniform_sum(len(traits))
        # student_portrait = {t: mapping[v] for t, v in zip(traits, levels)}

        # self.study_phase = study_phase
        # self.system_prompt = self.prompt.student_prompt['system_prompt'].format(
        #     study_phase = self.study_phase,
        #     student_portrait = student_portrait
        # )

        # return student_portrait


    def behavior_simulator(self, pred_behavior: str, student_info: StudentInfo, history: List[Tuple[str, str]]) -> str:
        """根据Simulator预测得到的行为, 来模拟生成一致的回复"""
        
        history_info = "".join([f"{item[0]}: {item[1]}\n\n" for item in history])
        
        control_response = ""
        evaluate = ""
        threshold = 4
        refine_times = 5

        best_score = -1
        best_response = ""
        best_evaluate = ""
        for i in range(refine_times):
            hint_prompt = self.prompt.student_prompt['response_given_behavior'].format(
                    study_phase = self.study_phase,
                    student_portrait = self.student_portrait,
                    pred_behavior = pred_behavior,
                    history = history_info,
                )
            
            if best_response != "" and best_evaluate != "":
                _prompt = self.prompt.student_prompt['response_given_behavior_with_evaluate'].format(
                    pre_response = best_response,
                    evaluate = best_evaluate
                )
                hint_prompt += _prompt
            else:
                pass

            messages = []
            messages.append({"role": "user", "content": hint_prompt})
            control_response = self.llm.chat(messages)

            # 评估, 设置相似度阈值
            evaluate = self.simulator.eval_behavior_similarity(history, control_response=control_response, pred_behavior=pred_behavior)
            score = evaluate.split('<sep>')[0].replace('(', '').replace(')', '')
            try:
                score = int(score)
            except:
                score = 1

            # 记录最好的回复结果
            if score >= best_score:
                best_score = score
                best_response = control_response
                best_evaluate = evaluate

            if score >= threshold:
                break

        return best_response, best_evaluate


    def respond(self, student_info: StudentInfo, history: List[Tuple[str, str]], flag_re_answer: bool = False) -> str:

        if len(history) == 0:
            return f"{student_info.question}"
        
        if flag_re_answer:
            _history = deepcopy(history)
            if self.language == "zh":
                _history.append(("teacher", "回答得很棒！现在你来重新做一下这道题吧。"))
            else:
                _history.append(("teacher", "What a great answer! Now, please do this problem again."))
            history = _history

        if self.student_simulator_type == "freedom" or flag_re_answer: # 最后一次重新回答不需要模拟了, 直接按照对话历史来回复感觉就可以
            # 不给定预测的行为, 直接以多轮对话的形式来对话
            self_is = "student"
            # 对于Student Agent, user是teacher, assistant是student
            context_prompt = f"{student_info.question}"
            # role specified prompt, role setting and context info
            messages: List[Dict[str, str]] = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": context_prompt}
            ]
            for speaker, content in history:
                if speaker == self_is:
                    role = "assistant"  # we are the assistant when our past turns appear
                else:
                    role = "user"       # the other party becomes user turns
                messages.append({"role": role, "content": content})

            response = self.llm.chat(messages)
            pred_behavior = ""
        
        elif self.student_simulator_type == "cogsim":
            # 行为预测, 模拟回复生成
            pred_behavior = self.simulator.behavior_prediction(history, self.student_portrait)
            response, evaluate = self.behavior_simulator(pred_behavior, student_info, history)
            self.student_simulator_info.append(
                {
                    "history": deepcopy(history),
                    "student_portrait": self.student_portrait,
                    "knowledge_graph": self.simulator.get_knowledge_description(self.simulator.knowledge_graph),
                    "pred_behavior": pred_behavior,
                    "response": response,
                    "evaluate": evaluate
                }
            )
            
            # self.simulator.update_konwledge_net(question = student_info.question, history = history)

        elif self.student_simulator_type == "simplesim":
            self_is = "student"
            context_prompt = f"{student_info.question}"
            messages: List[Dict[str, str]] = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": context_prompt}
            ]
            for speaker, content in history:
                if speaker == self_is:
                    role = "assistant"  # we are the assistant when our past turns appear
                else:
                    role = "user"       # the other party becomes user turns
                messages.append({"role": role, "content": content})

            response = self.llm.chat(messages)
            pred_behavior = ""
            
        else:
            raise NotImplementedError

        return response, pred_behavior

class StuSimulator:
    def __init__(self, llm: VLLMClient, language = "zh") -> None:
        self.llm = llm
        self.knowledge_graph: nx.DiGraph = None
        
        if language == "zh":
            import prompt as prompt
        else:
            import prompt_en as prompt
        self.language = language
        self.prompt = prompt


    def entity_extraction(self, info: TeacherInfo):
        """构建题目对应的知识网络, 并创建有向图"""
        input_info = self.prompt.student_simulator_prompt["get_library"].format(
            question = info.question,
            difficulties = info.difficulties,
            answer = info.answer,
            solution = info.solution
        )
        input_text = self.prompt.student_simulator_prompt['knowledge_extrator'].format(input_text = input_info)

        messages = []
        messages.append({"role": "user", "content": input_text})
        response = self.llm.chat(messages)
        
        # entity_extract_max_times = 0
        # for _ in range(entity_extract_max_times):
        #     messages.append({"role": "assistant", "content": response})
        #     continue_prompt = self.prompt.student_simulator_prompt['continue_prompt']
        #     messages.append({"role": "user", "content": continue_prompt})
        #     extra_response = self.llm.chat(messages)
        #     response += extra_response

        tuple_delimiter = self.prompt.student_simulator_prompt['default_tuple_delimiter']
        record_delimiter = self.prompt.student_simulator_prompt['default_record_delimiter']
        completion_delimiter = self.prompt.student_simulator_prompt['default_completion_delimiter']
        records = split_string_by_multi_markers(
            response,
            [record_delimiter, completion_delimiter],
        )
        maybe_nodes = defaultdict(list)
        maybe_edges = defaultdict(list)
        for record in records:
            record = re.search(r"\((.*)\)", record)
            if record is None:
                continue
            record = record.group(1)
            record_attributes = split_string_by_multi_markers(
                record, [tuple_delimiter]
            )
            if_entities = handle_single_entity_extraction(
                record_attributes, ""
            )
            if if_entities is not None:
                maybe_nodes[if_entities["entity_name"]].append(if_entities)
                continue
            
            if_relation = handle_single_relationship_extraction(
                record_attributes, ""
            )
            if if_relation is not None:
                maybe_edges[(if_relation["src_id"], if_relation["tgt_id"])].append(
                    if_relation
                )

        # 构建有向图结构
        knowledge_graph = nx.DiGraph()
        for node_group in maybe_nodes.values():
            for node in node_group:
                if "description" not in node.keys():
                    continue
                if node["entity_name"] == "":
                    continue
                knowledge_graph.add_node(
                    node["entity_name"],
                    mastery_level=node.get("entity_type", "Unknown"),
                    description=node.get("description", "empty")
                )
        for edge_group in maybe_edges.values():
            for edge in edge_group:
                if edge["src_id"] == "" or edge["tgt_id"] == "":
                    continue
                knowledge_graph.add_edge(
                    edge["src_id"],
                    edge["tgt_id"],
                    relation=edge.get("description", ""),
                    weight=edge.get("weight", 1.0)
                )
        # try:
        #     self.get_knowledge_description(knowledge_graph)
        # except:
        #     print()


        return knowledge_graph

    def init_matery_level(self, knowledge_graph: nx.Graph, init_method="new"):
        """随机初始化学生知识点的掌握情况"""
        
        levels = ["Poor", "Fair", "Good"]
        
        if init_method == "simple":
            # 简单随机初始化
            probs = [0.3, 0.4, 0.3]
            for node in knowledge_graph.nodes:
                knowledge_graph.nodes[node]["mastery_level"] = np.random.choice(levels, p=probs)
        elif init_method == "new":
            # 启发式初始化, 根据节点的入度来评估难度, 
            # 入度越多, 说明需要更多的基础知识关联, 因此难度更大
            # 难度越高的节点掌握的概率越低

            # 归一化入度
            in_degrees = dict(knowledge_graph.in_degree())
            # norm_degrees = normalize_list(in_degrees.values())
            # 用三个高斯分布来建模
            norm_degrees = [item / (max(list(in_degrees.values())) + 1e-6) for item in list(in_degrees.values())]
            centers = {"Good": 0.2, "Fair": 0.5, "Poor": 0.8}
            sigma = 0.3
            probs = {} # norm_d越大, Poor的概率越大
            for d in norm_degrees:
                probs[d] = {}
                for level, mu in centers.items():
                    probs[d][level] = np.exp(-((d - mu) ** 2) / (2 * sigma ** 2))
                # 归一化概率
                total = sum(probs[d].values())
                probs[d] = {key: (item/total) for key, item in probs[d].items()}
            # 根据概率赋值
            for i, node in enumerate(knowledge_graph.nodes):
                cur_d = norm_degrees[i]
                cur_p = list(probs[cur_d].values())
                # print(cur_p)
                knowledge_graph.nodes[node]["mastery_level"] = str(np.random.choice(levels, p=cur_p))
        else:
            raise ValueError

        return knowledge_graph


    def prototype_construction(self, info: TeacherInfo) -> None:
        """构建学生的知识图谱"""
        # 创建知识网络
        knowledge_graph = self.entity_extraction(info)
        
        # 随机初始化知识网络的掌握情况
        knowledge_graph = self.init_matery_level(knowledge_graph)
        self.knowledge_graph = knowledge_graph



    def behavior_prediction(self, history: dict, student_portrait: dict) -> str:
        """
        根据用户的知识网络以及用户画像预测可能的行为.

        Args:
            history (dict): 对话历史
            student_portrait (dict): 用户画像
            knowledge_graph (nx.DiGraph): 知识网络
            
        Returns:
            behavior (str): 预测的行为
        
        """
        history_str = str(history)
        student_portrait_str = str(student_portrait)
        question = [item[1] for item in history if item[0] == 'teacher'][-1]

        knowledge_desc = self.get_knowledge_description(self.knowledge_graph)

        hint_prompt = self.prompt.student_simulator_prompt['behavior_predict'].format(
            history = history_str,
            user_profile = student_portrait_str,
            knowledge_graph = knowledge_desc,
            question = question
        )

        messages = []
        messages.append({"role": "user", "content": hint_prompt})
        pred_behavior = self.llm.chat(messages)
        
        # blocks = re.findall(r"回复类型:\s*(.*?)\s*行为预测:\s*(.*?)\s*预测理由:\s*(.*)", pred_behavior, re.DOTALL)[0]
        return pred_behavior


    def update_konwledge_net(self, question: str, history: List) -> None:
        """
        根据对话的历史来更新用户的知识点网络
        
        """
        knowledge_desc = self.get_knowledge_description(self.knowledge_graph)

        input_text = self.prompt.student_simulator_prompt['update_knowledge'].format(
            question = question,
            knowledge_graph = knowledge_desc,
            history = history
        )
        messages = []
        messages.append({"role": "user", "content": input_text})
        response = self.llm.chat(messages)
        
        # 解析knowledge_graph
        tuple_delimiter = self.prompt.student_simulator_prompt['default_tuple_delimiter']
        record_delimiter = self.prompt.student_simulator_prompt['default_record_delimiter']
        completion_delimiter = self.prompt.student_simulator_prompt['default_completion_delimiter']
        records = split_string_by_multi_markers(
            response,
            [record_delimiter, completion_delimiter],
        )
        
        def _handle_single_entity_extraction(record_attributes: list[str], chunk_key: str):
            if len(record_attributes) < 3 or record_attributes[0] != '"entity"':
                return None
            # add this record as a node in the G
            entity_name = clean_str(record_attributes[1].upper())
            if not entity_name.strip():
                return None
            entity_mastery_level = clean_str(record_attributes[2])
            return dict(
                entity_name=entity_name,
                mastery_level=entity_mastery_level
            )

        for record in records:
            record = re.search(r"\((.*)\)", record)
            if record is None:
                continue
            record = record.group(1)
            record_attributes = split_string_by_multi_markers(record, [tuple_delimiter])
            if_entities = _handle_single_entity_extraction(record_attributes, "")
            if if_entities is not None:
                entity_name = if_entities["entity_name"]
                mastery_level = if_entities["mastery_level"]
                if entity_name not in self.knowledge_graph.nodes._nodes.keys():
                    continue
                if mastery_level != self.knowledge_graph.nodes[entity_name]['mastery_level']:
                    # 更新学生掌握状态
                    self.knowledge_graph.nodes[entity_name]['mastery_level'] = mastery_level
        
        
        return self.knowledge_graph




    
    def get_knowledge_description(self, knowledge_graph: nx.DiGraph):
        """生成知识网络的描述"""
        nodes = knowledge_graph.nodes
        nodes_desc = ""
        edges = knowledge_graph.edges
        edges_desc = ""
        for n in nodes:
            mastery_level = nodes[n]['mastery_level']
            if 'description' in nodes[n].keys():
                desc = nodes[n]['description']
            else:
                desc = " "
            nodes_desc += f"({n}, {mastery_level}, {desc})\n"
        for e in edges:
            source, target = e
            relation_ship = edges[e]['relation']
            edges_desc += f"({source}, {target}, {relation_ship})\n"
        
        knowledge_desc = self.prompt.student_simulator_prompt['knowledge_description'].format(
            node_description = nodes_desc,
            edge_description = edges_desc
        )
        return knowledge_desc

    def eval_behavior_similarity(self, history: List, control_response: str, pred_behavior: str):
        """判断学生可控生成的回复与预测意图之间的相似度"""
        # 最新一轮的回复
        
        history = str(history)
        eval_prompt = self.prompt.student_simulator_prompt['action_similarity_eval'].format(
            history = history,
            pred_behavior = pred_behavior,
            control_response = control_response
        )
        messages = []
        messages.append({"role": "user", "content": eval_prompt})
        score = self.llm.chat(messages)
        return score



if __name__ == '__main__':
    student = StudentAgent(llm=None)

    for _ in range(20):
        print(student.generate_student_portrait())






