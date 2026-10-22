#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Socratic Teacher–Student multi-turn dialogue over a vLLM OpenAI-compatible API.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Any, Optional, DefaultDict
import networkx as nx
import random

sys.path.insert(0, "./code/Agent_infer")
from utils import *
from student import StudentAgent, StudentInfo, StuSimulator
from teacher import TeacherAgent, TeacherInfo


# -------------------------- Dialogue -------------------------- #
class Dialogue:
    def __init__(self, teacher: TeacherAgent, student: StudentAgent, verify: Verify, max_turns: int = 8, save_path: str = ""):
        self.teacher = teacher
        self.student = student
        self.verify = verify
        self.max_turns = max_turns
        self.save_path = save_path
        self.all_conversation = [] # [history, ..]
        self.history: List[Tuple[str, str]] = []  # (speaker, content)

        self.save_path = self.save_path

    def conversation_end(self, teacher_msg: str) -> bool:
        if "[END]" in teacher_msg[-50:]:
            return True
        else:
            return False

    def step(self, teacher_info: TeacherInfo, student_info: StudentInfo) -> bool:
        """Run one teacher->student round. Return True if finished."""
        # Teacher turn
        teacher_msg = self.teacher.respond(teacher_info, self.history)
        self.history.append(("teacher", teacher_msg))
        # print(f"[Teacher]:\n{teacher_msg}\n")
        
        # Check termination
        if self.conversation_end(teacher_msg):
            # TODO: 对话完成之后, 让学生再总结答题过程(主要用判断最终教学是否正确)
            final_solution, pred_behavior = self.student.respond(student_info, self.history, flag_re_answer=True)
            return True, final_solution
        
        # Student turn
        student_msg, pred_behavior = self.student.respond(student_info, self.history)
        self.history.append(("student", student_msg))

        return False, ""
        

    def run(self, dataset, args) -> List[Tuple[str, str]]:
        for i, data_item in enumerate(dataset):
            # ======================= 信息初始化 =======================

            # 初始化教师
            self.history = []
            item_id = data_item['id']
            
            assert 'question' in data_item.keys(), f"{data_item}"
            assert 'answer' in data_item.keys(), f"{data_item}"


            if 'solution' not in data_item.keys():
                data_item['solution'] = ""
            if 'difficulty_point' not in data_item.keys():
                data_item['difficulty_point'] = ""
            if 'subject' not in data_item.keys():
                data_item['subject'] = ""

            
            if args.inference:
                # 推理时, 不能看答案
                teacher_info = TeacherInfo(
                    question=data_item['question'], 
                    answer="",
                    solution="",
                    difficulties=""
                )
            else:
                # 构建数据集, 可以看答案, 不需要给解题过程, 会影响教师教学
                teacher_info = TeacherInfo(
                    question=data_item['question'],
                    answer=data_item['answer'],
                    solution="",
                    difficulties=""
                )
            save_teacher_info = TeacherInfo(
                    question=data_item['question'],
                    answer=data_item['answer'],
                    solution=data_item['solution'],
                    difficulties=data_item['difficulty_point']
                ) # 用来给RM提供信息
            
            # 初始化学生信息
            self.student.student_simulator_info = []
            self.student.student_portrait = self.student.generate_student_portrait(data_item['subject'], args)  # 在这里初始化了system_prompt
            # 学生画像

            student_info = StudentInfo(question=data_item['question'])

            # 初始化学生模拟器
            self.student.simulator = StuSimulator(llm = self.student.llm, language = self.student.language)
            self.student.simulator.prototype_construction(info = teacher_info)
            # ======================================================= 
            

            # ======================= 开始对话 =======================
            # Turn 0: Init conversation
            # 先由学生询问问题开始, 接下来进行教学-学生互动
            student_msg = self.student.respond(student_info, self.history)
            self.history.append(("student", student_msg))
            for t in range(self.max_turns):
                finished, final_solution = self.step(teacher_info, student_info)
                if finished:
                    break
            
            self.all_conversation.append(self.history)
            # =======================================================


            # ======================= 奖励信号 =======================
            # TODO: 得到另外一个客观指标: 答案泄露率
            try:
                verify_result = self.verify.judge(question=teacher_info.question, solution=final_solution, ground_truth=teacher_info.answer)
            except Exception as e:
                # print(e)
                verify_result = ""
            # =======================================================


            student_simulator_save_data = self.student.student_simulator_info
            self.save(student_simulator_save_data, f"{data_item['id']}_stu_simulator")
            
            conversation_save_data = {
                'id': item_id,
                'input_teacher_info': asdict(teacher_info), # 真正输入的teacher_info
                'teacher_info': asdict(save_teacher_info), # 给RM提供信息的info
                'student_info': asdict(student_info),
                'student_portrait': self.student.student_portrait,
                'conversation': self.history,
                'rounds': int(len(self.history) / 2),
                'final_solution': final_solution,
                'judge_result': verify_result
            }
            self.save(conversation_save_data, data_item['id'])


    def save(self, save_data: dict, id: str):
        "save conversation to json file"
        json_path = os.path.join(self.save_path, f"{id}.json")
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path, exist_ok=True)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=4, ensure_ascii=False)
        return



def main(args):
    # read dataset
    if args.dataset.endswith(".json"):
        with open(args.dataset, "r", encoding="utf-8") as f:
            dataset = json.load(f)
    else:
        raise ValueError

    # random.shuffle(dataset)

    student_llm = VLLMClient(
        base_url=args.student_url, 
        api_key=args.student_key, 
        model=args.student_model,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        seed=args.seed
    )
    teacher_llm = VLLMClient(
        base_url=args.teacher_url, 
        api_key=args.teacher_key, 
        model=args.teacher_model, 
        temperature=args.temperature, 
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens, 
        seed=args.seed
    )
    verify_llm = VLLMClient(
        base_url=args.verify_url,
        api_key=args.verify_key,
        model=args.verify_model,
        temperature=0.1,
        top_p=1.0,
        top_k=-1,
        max_tokens=128,
    )
    
    teacher = TeacherAgent(llm = teacher_llm)
    student = StudentAgent(llm = student_llm, simulator_type = args.simulator_type)
    verify = Verify(verify_llm)

    save_path = os.path.join(args.save_path, now_str())
    driver = Dialogue(teacher = teacher, student = student, verify=verify, max_turns=args.max_turns, save_path=save_path)
    driver.run(dataset, args)

    print("Done.")



if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Socratic Teacher–Student")
    p.add_argument("--dataset", type=str, default="./dataset/data_XF/query_sft_slow_thinking_select_grade/小学初中/query_kouti_qieti.json")
    p.add_argument("--exist_file", type=str, default="None")
    p.add_argument("--save_path", type=str, default="./experiment/Agent_infer/dialogue_construct/debug/")
    p.add_argument("--student_url", type=str, default="http://127.0.0.1:9855/v1")
    p.add_argument("--student_key", type=str, default="token-123456")
    p.add_argument("--student_model", type=str, default="./pretrained_models/DeepSeek-V3.2/")
    p.add_argument("--simulator_type", type=str, default="simplesim", help="freedom, cogsim, simplesim")
    p.add_argument("--teacher_url", type=str, default="http://127.0.0.1:9855/v1")
    p.add_argument("--teacher_key", type=str, default="token-123456")
    p.add_argument("--teacher_model", type=str, default="./pretrained_models/DeepSeek-V3.2/")
    p.add_argument("--verify_url", type=str, default="http://127.0.0.1:9855/v1")
    p.add_argument("--verify_key", type=str, default="token-123456")
    p.add_argument("--verify_model", type=str, default="./pretrained_models/xVerify-3B-Ia/")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--top_k", type=float, default=50)
    p.add_argument("--max_tokens", type=int, default=8192)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max_turns", type=int, default=20)
    p.add_argument("--inference", type=str, default='False', help="construct dataset: False, inferen: True")
    
    args = p.parse_args()
    
    main(args)



