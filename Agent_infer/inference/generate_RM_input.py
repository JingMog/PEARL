import json
import os
from transformers import AutoTokenizer
from tqdm import tqdm
from prompt import *
import argparse

import sys



def generate_input_text(args):
    """生成RM推理数据, 只需要构建input_text属性即可"""

    conversation_path = args.dataset_path
    model_path = args.model_path
    save_path = args.save_path
    
    # 只需要一个属性:
    # input_text
    with open(conversation_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    for i in tqdm(range(len(dataset))):
        # conversation = json.dumps(dataset[i], ensure_ascii=False, indent=2)

        if args.prompt_version == "RM_all":
            input_prompt = reward_model_prompt.format(
                question = dataset[i]['teacher_info']['question'],
                answer = dataset[i]['teacher_info']['answer'],
                solution = dataset[i]['teacher_info']['solution'],
                student_portrait = dataset[i]['student_portrait'],
                conversation = dataset[i]['conversation'],
                max_turns = dataset[i]['rounds']
            )
        elif args.prompt_version == "RM_tidy":
            input_prompt = reward_model_prompt_reduce_explation.format(
                question = dataset[i]['teacher_info']['question'],
                answer = dataset[i]['teacher_info']['answer'],
                solution = dataset[i]['teacher_info']['solution'],
                student_portrait = dataset[i]['student_portrait'],
                conversation = dataset[i]['conversation'],
                max_turns = dataset[i]['rounds']
            )
        else:
            raise ValueError


        messages = [
            {"role": "user", "content": input_prompt}
        ]

        if "DeepSeek-V3.2" in model_path:
            sys.path.insert(0, "./pretrained_models/DeepSeek-V3.2/encoding/")
            from encoding_dsv32 import encode_messages, parse_message_from_completion_text
            encode_config = dict(thinking_mode="chat", drop_thinking=True, add_default_bos_token=True)
            # messages -> string
            input_text = encode_messages(messages, **encode_config)
        else:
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
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=4, ensure_ascii=False)




if __name__ == '__main__':
    p = argparse.ArgumentParser(description="Socratic Teacher–Student")
    p.add_argument("--dataset_path", type=str, default="./dataset/Teacher_RM_train_data/score_train_dataset/score_train_dataset/train_v3_20260126_split_Gemini_3_pro/val_dataset.json")
    p.add_argument("--model_path", type=str, default="./pretrained_models/Qwen3-32B/")
    p.add_argument("--save_path", type=str, default="./code/Agent_infer/RM_inference_sh/260129_infer_RM_train_v2_split/RM_train_v2_RM_Gemini//data/input.json")
    p.add_argument("--prompt_version", type=str, default="RM_all", help="RM_all, RM_tidy, ...")
    args = p.parse_args()

    print(args)

    generate_input_text(args)






