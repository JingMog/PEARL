import json
import os
from transformers import AutoTokenizer
from tqdm import tqdm
from prompt import *
import argparse
import copy
import sys


ts_rm_prompts = {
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


def generate_input_text(args):
    """生成RM推理数据, 只需要构建input_text属性即可"""

    conversation_path = args.dataset_path
    model_path = args.model_path
    save_path = args.save_path
    
    # 只需要一个属性:
    # input_text
    with open(conversation_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    input_text_dataset = []


    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    for i in tqdm(range(len(dataset))):
        dialogue_info = {
            "question": dataset[i]['teacher_info']['question'],
            "answer": dataset[i]['teacher_info']['answer'],
            "solution": dataset[i]['teacher_info']['solution'],
            "student_portrait": dataset[i]['student_portrait'],
            "conversation": dataset[i]['conversation'],
            "max_turns": dataset[i]['rounds'],
        }

        for prompt_key in ts_rm_prompts.keys():
            prompt_template = ts_rm_prompts[prompt_key]
            input_prompt = prompt_template.format(
                question=dialogue_info["question"],
                answer=dialogue_info["answer"],
                solution=dialogue_info["solution"],
                student_portrait=dialogue_info.get("student_portrait", ""),
                conversation=dialogue_info["conversation"],
                max_turns=dialogue_info["max_turns"]
            )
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
            new_item = copy.deepcopy(dataset[i])
            new_item['input_text'] = input_text
            input_text_dataset.append(new_item)

    print(save_path)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(input_text_dataset, f, indent=4, ensure_ascii=False)





if __name__ == '__main__':
    p = argparse.ArgumentParser(description="Socratic Teacher–Student")
    p.add_argument("--dataset_path", type=str, default="./experiment/Agent_infer/Teacher_Model_Test/agent_sample_sh/Teacher_test_260104/Teacher_[30B_SFT_v2_step_200]_Student_[Qwen3_3B_CogSim]_RM_[train_v2_ep1]/0/sample_dataset_total.json")
    p.add_argument("--model_path", type=str, default="./pretrained_models/Qwen3-32B/")
    p.add_argument("--save_path", type=str, default="./code/Agent_infer/agent_sample_sh/Teacher_test_260206/20260206_Teacher_[30B-A3B]_Student_[Qwen3_32B_CogSim]/data/input.json")
    args = p.parse_args()

    print(args)

    generate_input_text(args)






