#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse
import json
import os
import sys
from multiprocessing import Manager, Pool, set_start_method
from six.moves import queue
import logging
logger = logging.getLogger(__name__)
from tqdm import tqdm
import random


sys.path.insert(0, "./code/Agent_infer")

from agent.conversation import Dialogue, VLLMClient, TeacherAgent, StudentAgent, Verify, now_str
from agent.utils import contains_chinese


def do_single_task(params, args, records_queue, records_queue_lock, shared_params={}):
    line = params["line"]
    line_id = params["line_id"]
    test_dataset = [line]

    teacher_llm = params["teacher_llm"]
    student_llm = params["student_llm"]
    verify_llm  = params["verify_llm"]


    # 判断中英文
    is_chinese = contains_chinese(line['question'])
    if is_chinese:
        language = 'zh'
    else:
        language = 'en'
    

    teacher = TeacherAgent(llm = teacher_llm, language = language)
    student = StudentAgent(llm = student_llm, simulator_type = args.simulator_type, language = language)
    verify = Verify(verify_llm)
    dialogue = Dialogue(teacher=teacher, student=student, verify=verify, max_turns=args.max_turns, save_path=args.save_path)
    
    dialogue.run(test_dataset, args)


    


def try_do_single_task(params, args, records_queue, records_queue_lock, shared_params={}):
    try:
        do_single_task(params, args, records_queue, records_queue_lock, shared_params)
    except Exception as e:
        print(f"Error {e}")
    if records_queue_lock is not None:
        with records_queue_lock:
            records_queue.put(1)


def main(args):
    # 读取数据集
    test_dataset = json.load(open(args.dataset)) # 读取数据集
    if args.continue_sample:
        logger.info(f"continue inference, loading existing files in {args.save_path}")
        exist_file_id = []
        for root, dirs, files in os.walk(args.save_path):
            for filename in files:
                # filepath = os.path.join(root, filename)
                if 'stu' not in filename and 'dataset_totla' not in filename and filename.endswith('.json'):
                    exist_file_id.append(filename.replace('.json', ''))
        exist_file_id = set(exist_file_id)

        new_test_dataset = []
        for item in tqdm(test_dataset):
            if item['id'] in exist_file_id:
                continue
            else:
                new_test_dataset.append(item)
        test_dataset = new_test_dataset


    if args.exist_file != 'None' and os.path.exists(args.exist_file):
        logger.info(f'load exist dataset file: {args.exist_file}')
        exist_file_dataset = json.load(open(args.exist_file))
        exist_file_id = [item['id'] for item in exist_file_dataset]
        exist_file_id = set(exist_file_id) # 去重
        new_test_dataset = []
        for item in tqdm(test_dataset):
            if item['id'] in exist_file_id:
                continue
            else:
                new_test_dataset.append(item)
        test_dataset = new_test_dataset
    logger.info(f'len_test_datasets: {len(test_dataset)}')

    # random.shuffle(test_dataset)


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
    save_path = os.path.join(args.save_path, now_str())
    args.save_path = save_path

    # init metrics
    manager = Manager()
    records_queue = manager.Queue()
    records_queue_lock = manager.Lock()

    shared_params = {}
    all_tasks = []
    line_id = -1
    
    
    lines = test_dataset
    if args.num_workers <= 1:
        for line in tqdm(lines):
            line_id += 1
            params = {}
            params["line"] = line
            params["line_id"] = line_id
            params["teacher_llm"] = teacher_llm
            params["student_llm"] = student_llm
            params["verify_llm"] = verify_llm


            cur_task = (params, args, records_queue, records_queue_lock, shared_params)
            do_single_task(*cur_task)
            if line_id > 10:
                break
    else:
        for line in tqdm(lines):
            line_id += 1
            params = {}
            params["line"] = line
            params["line_id"] = line_id
            params["teacher_llm"] = teacher_llm
            params["student_llm"] = student_llm
            params["verify_llm"] = verify_llm
            
            cur_task = (params, args, records_queue, records_queue_lock, shared_params)
            all_tasks.append(cur_task)
            # if line_id >= 25:
            #     break

        def print_error(error):
            print("error:", error)

        poolSize = args.num_workers
        pool = Pool(poolSize)
        pool.starmap_async(try_do_single_task, all_tasks, error_callback=print_error)
        pool.close()
        tq = tqdm(total=len(all_tasks))
        count = 0
        print("begin")
        #try:
        while count < len(all_tasks):
            try:
                c = records_queue.get_nowait()
            except queue.Empty:
                continue
            count += 1
            tq.update(1)

        pool.join()





if __name__ == '__main__':
    p = argparse.ArgumentParser(description="Socratic Teacher–Student")
    p.add_argument("--dataset", type=str, default="./dataset/data_XF/query_sft_slow_thinking_select_grade/小学初中/query_kouti_qieti.json")
    p.add_argument("--exist_file", type=str, default="None")
    p.add_argument("--save_path", type=str, default="./experiment/Agent_infer/dialogue_construct/debug/")
    p.add_argument("--student_url", type=str, default="http://172.0.0.1:9855/v1")
    p.add_argument("--student_key", type=str, default="token-123456")
    p.add_argument("--student_model", type=str, default="./pretrained_models/DeepSeek-V3.2/")
    p.add_argument("--simulator_type", type=str, default="simplesim", help="freedom, cogsim, simplesim")
    p.add_argument("--teacher_url", type=str, default="http://172.0.0.1:9855/v1")
    p.add_argument("--teacher_key", type=str, default="token-123456")
    p.add_argument("--teacher_model", type=str, default="./pretrained_models/DeepSeek-V3.2/")
    p.add_argument("--verify_url", type=str, default="http://172.0.0.1:9855/v1")
    p.add_argument("--verify_key", type=str, default="token-123456")
    p.add_argument("--verify_model", type=str, default="./pretrained_models/DeepSeek-V3.2/")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--top_k", type=float, default=50)
    p.add_argument("--max_tokens", type=int, default=8192)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max_turns", type=int, default=15)
    p.add_argument("--inference", type=str, default='False', help="construct dataset: False, inferen: True")
    p.add_argument("--continue_sample", type=str, default='True')
    p.add_argument("--num_workers", type=int, default=1)
    args = p.parse_args()

    if args.inference == 'True':
        args.inference = True
    else:
        args.inference = False
    
    if args.continue_sample == 'True':
        args.continue_sample = True
    else:
        args.continue_sample = False


    set_start_method("spawn")
    rank = 0
    logging.basicConfig(
        format="Node[{}] %(asctime)s - %(levelname)s - %(message)s".format(rank),
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout)
            ]
    )
    logger.setLevel(logging.INFO)


    main(args)




