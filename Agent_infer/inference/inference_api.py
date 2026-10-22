import os
import logging
import math
import numpy as np
import re
import pickle
import copy
from typing import List, Callable, Tuple, Dict, Iterator, Iterable, Union
import re
import requests
import sys 
import json
from tqdm import tqdm
import copy
import random
import argparse
import warnings
import logging
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")
from six.moves import queue
from multiprocessing import Manager, Pool
from transformers import AutoTokenizer


sys.path.append('./code/Agent_infer')


def split_list(lst, n=4):
    return [lst[i:i + n] for i in range(0, len(lst), n)]

def expand_list(input_list, times=3):
    return [item for item in input_list for _ in range(times)]


def chat_with_policy(input_text, max_length, top_p, top_k, temperature, model_name, model_url):
    data = {
        "model": model_name,
        "prompt": input_text,
        "max_tokens": max_length,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "include_stop_str_in_output": True,
    }
    headers = {"Authorization": "Bearer token-123456"}
    res = requests.post(f"{model_url}/completions", headers=headers, json=data)
    try:
        output = res.json()["choices"][0]
        output_text = output["text"]

    except Exception as e:
        print(res.json())
        print(e)
        output_text = ""
    return output_text
    

def interaction_sample(test_item, args, tokenizer):
    
    max_response_len = args.max_len
    top_p = args.top_p
    top_k = args.top_k
    temperature = args.temperature

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)


    # item_id = test_item['id']
    input_text = test_item['input_text']
    
    _len = len(tokenizer.encode(input_text))
    max_length = max_response_len - _len
    max_length = max(1, max_length)
    
    policy_response = chat_with_policy(input_text, max_length=max_length, top_p=top_p, top_k=top_k, temperature=temperature, model_name=args.model_path, model_url=args.model_url)
    
    # save result
    test_item['response'] = policy_response
    
    save_path = os.path.join(args.output_dir, f'sample_all_result.jsonl')
    with open(save_path, "a", encoding='utf-8') as f:
        f.write(json.dumps(test_item, ensure_ascii=False) + "\n")


def do_single_task(params, args, records_queue, records_queue_lock, shared_params={}):
    line = params["line"]
    line_id = params["line_id"]
    tokenizer = params["tokenizer"]

    interaction_sample(test_item=line, args=args, tokenizer=tokenizer)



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
    test_dataset = json.load(open(args.dataset_path)) # 读取数据集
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
    
    if args.continue_sample:
        logger.info(f"continue inference, loading existing files in {os.path.dirname(args.output_dir)}")
        exist_file_id = []
        for root, dirs, files in os.walk(os.path.dirname(args.output_dir)):
            for filename in files:
                filepath = os.path.join(root, filename)
                if not filepath.endswith(".jsonl"):
                    continue
                with open(filepath, 'r', encoding='utf-8') as f:
                    for line in f:
                        exist_file_id.append(json.loads(line)['id'])
        exist_file_id = set(exist_file_id)

        new_test_dataset = []
        for item in tqdm(test_dataset):
            if item['id'] in exist_file_id:
                continue
            else:
                new_test_dataset.append(item)
        test_dataset = new_test_dataset


    test_dataset = expand_list(test_dataset, args.best_of_n)
    logger.info(f'len_test_datasets: {len(test_dataset)}')
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    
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
            params["tokenizer"] = tokenizer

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
            params["tokenizer"] = tokenizer
            
            cur_task = (params, args, records_queue, records_queue_lock, shared_params)
            all_tasks.append(cur_task)
            # if line_id > 100:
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, default='./code/Agent_infer/RM_inference_sh/1201_conversation_sample_score/RM_DeepSeek_V3.2/data/sample_dataset_0.json') # 
    parser.add_argument("--exist_file", type=str, default='None')
    parser.add_argument("--output_dir", type=str, default='./experiment/Reward_model/RM_inference_sh/1201_conversation_sample_score/RM_DeepSeek_V3.2/')
    parser.add_argument("--model_path", type=str, default='./pretrained_models/Kimi-K2-Instruct/') # policy model
    parser.add_argument("--model_url", type=str, default="http://172.0.0.1:9876/v1")
    parser.add_argument("--best_of_n", type=int, default=1) # BoN
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_len", type=int, default=20000)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--continue_sample", type=str, default='False')

    args = parser.parse_args()
    

    if args.continue_sample == 'True':
        args.continue_sample = True
    else:
        args.continue_sample = False

    from datetime import datetime
    now = datetime.now()
    current_time_str = now.strftime("%Y%m%d%H")
    dataset_name = args.dataset_path.split('/')[-1].replace('.json', '')
    exp_name = f'BoN_{args.best_of_n}_[{dataset_name}]_{current_time_str}'
    par_dir = args.output_dir
    args.output_dir = os.path.join(args.output_dir, exp_name)
    if os.path.exists(args.output_dir):
        dirs = os.listdir(par_dir)
        # 统计同名的数量
        num = [item for item in dirs if exp_name in item]
        num_len = len(num)
        args.output_dir = args.output_dir + '_' + str(num_len+1)


    main(args)



