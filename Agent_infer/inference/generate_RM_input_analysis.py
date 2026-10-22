import json
import os
from transformers import AutoTokenizer
from tqdm import tqdm
from prompt_diagnose import *
import argparse


def generate_input_text(args):
    """生成RM推理数据, 只需要构建input_text属性即可"""

    conversation_path = args.dataset_path
    model_path = args.model_path
    save_path = args.save_path
    
    # 只需要一个属性:
    # input_text
    with open(conversation_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    dataset = dataset[:args.maxlen]

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    save_obj = [{}]*len(dataset)

    for i in tqdm(range(len(dataset))):
        json_obj = dataset[i]
        json_obj["conversation"] = json_obj["conversation"][1:]
        json_obj.pop("final_solution")
        conversation = json.dumps(json_obj, ensure_ascii=False, indent=2)
        if args.type == "acc":
            input_prompt = f"{diagnose_prompt} \n  {conversation}"
        else: 
            input_prompt = f"{cover_prompt} \n  {conversation}"
        messages = [
            {"role": "user", "content": input_prompt}
        ]
        try:
            input_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )
        except Exception as e:
            input_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        dataset[i]['input_text'] = input_text

    print(save_path)
    print(len(dataset))
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=4, ensure_ascii=False)




if __name__ == '__main__':
    p = argparse.ArgumentParser(description="Socratic Teacher–Student")
    p.add_argument("--dataset_path", type=str, default="./debug/[202511061424]_sample_dataset_total_[24972].json")
    p.add_argument("--model_path", type=str, default="./pretrained_models/Qwen3-8B/")
    p.add_argument("--save_path", type=str, default="./debug/processed_all.json")
    p.add_argument("--type", type=str, default="acc")
    p.add_argument("--maxlen", type=int, default=32000)
    args = p.parse_args()

    print(args)

    generate_input_text(args)






