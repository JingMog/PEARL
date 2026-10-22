import os
import logging
from typing import List, Callable, Tuple, Dict, Iterator, Iterable, Union, Any
from tqdm import tqdm
import re
import requests
import html
from transformers import AutoTokenizer
import datetime
from dataclasses import dataclass, asdict
from datetime import datetime
import sys

from prompt import verify_prompt


@dataclass
class StudentInfo:
    question: str


@dataclass
class TeacherInfo:
    question: str
    answer: str
    solution: str
    difficulties: str

def _remove_thinking_process(text):
    # 清除从开头开始直到第一个 </think>包括紧接其后的换行符
    pattern = r'^[\s\S]*?<\/think>\s*'
    
    return re.sub(pattern, '', text)


class VLLMClient:
    def __init__(self, base_url, api_key, model, temperature, top_p, top_k, max_tokens, seed=None):
        self.base_url = base_url
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.model = model
        self.seed = seed
        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

        # if OpenAI is None:
        #     raise RuntimeError(
        #         "OpenAI SDK not found. Please `pip install openai>=1.0.0` to use the OpenAI-compatible endpoint.")
        # self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def chat(self, input_text: Any) -> str:
        if isinstance(input_text, str):
            pass
        elif isinstance(input_text, List):
            if "DeepSeek-V3.2" in self.model:
                sys.path.insert(0, "./pretrained_models/DeepSeek-V3.2/encoding/")
                from encoding_dsv32 import encode_messages
                encode_config = dict(thinking_mode="chat", drop_thinking=True, add_default_bos_token=True)
                # messages -> string
                input_text = encode_messages(input_text, **encode_config)
            else:
                try:
                    input_text = self.tokenizer.apply_chat_template(
                        input_text,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False
                    )
                except Exception as e:
                    input_text =self.tokenizer.apply_chat_template(
                        input_text,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
        else:
            raise ValueError

        data = {
            "model": self.model,
            "prompt": input_text,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "include_stop_str_in_output": True,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        res = requests.post(f"{self.base_url}/completions", headers=headers, json=data)
        try:
            output = res.json()["choices"][0]
            # stop_reason = output["stop_reason"]
            # finish_reason = output["finish_reason"]
            output_text = output["text"]

            # clean reason content from response if exist
            output_text = _remove_thinking_process(output_text)
        except Exception as e:
            print(data)
            print(res.json())
            print(e)
            raise ValueError
        return output_text




def is_float_regex(value):
    return bool(re.match(r"^[-+]?[0-9]*\.?[0-9]+$", value))


# Refer the utils functions of the official GraphRAG implementation:
# https://github.com/microsoft/graphrag
def clean_str(input: Any) -> str:
    """Clean an input string by removing HTML escapes, control characters, and other unwanted characters."""
    # If we get non-string input, just give it back
    if not isinstance(input, str):
        return input

    result = html.unescape(input.strip())
    # https://stackoverflow.com/questions/4324790/removing-control-characters-from-a-string-in-python
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", "", result)

def split_string_by_multi_markers(content: str, markers: list[str]) -> list[str]:
    """Split a string by multiple markers"""
    if not markers:
        return [content]
    results = re.split("|".join(re.escape(marker) for marker in markers), content)
    return [r.strip() for r in results if r.strip()]

def handle_single_entity_extraction(
    record_attributes: list[str],
    chunk_key: str,
):
    if len(record_attributes) < 3 or record_attributes[0] != '"entity"':
        return None
    # add this record as a node in the G
    entity_name = clean_str(record_attributes[1].upper())
    if not entity_name.strip():
        return None
    entity_description = clean_str(record_attributes[2])
    entity_source_id = chunk_key
    return dict(
        entity_name=entity_name,
        entity_type="Unknown",
        description=entity_description,
        source_id=entity_source_id,
    )


def handle_single_relationship_extraction(
    record_attributes: list[str],
    chunk_key: str,
):
    if len(record_attributes) < 5 or record_attributes[0] != '"relationship"':
        return None
    # add this record as edge
    source = clean_str(record_attributes[1].upper())
    target = clean_str(record_attributes[2].upper())
    edge_description = clean_str(record_attributes[3])
    edge_source_id = chunk_key
    weight = (
        float(record_attributes[-1]) if is_float_regex(record_attributes[-1]) else 1.0
    )
    return dict(
        src_id=source,
        tgt_id=target,
        weight=weight,
        description=edge_description,
        source_id=edge_source_id,
    )


def normalize_list(values):
    vmin, vmax = min(values), max(values)
    if vmax == vmin:  # 避免除以 0
        return [0.0 for _ in values]
    return [(v - vmin) / (vmax - vmin) for v in values]


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M")


# ==========================批改模型==========================
class Verify():
    def __init__(self, llm: VLLMClient):
        self.llm = llm
        self.tokenizer = AutoTokenizer.from_pretrained(llm.model, trust_remote_code=True)


    def judge(self, question: str, solution: str, ground_truth: str) -> bool:

        user_input = verify_prompt.format(
            question=question,
            output=solution,
            answer=ground_truth
        )
        messages = [
            {"role": "user", "content": user_input}
        ]
        formatted_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        verify_result = self.llm.chat(formatted_prompt)
        if verify_result == 'Correct':
            return True
        else:
            return False


def contains_chinese(text: str) -> bool:
    """
    判断字符串中是否包含中文字符。
    
    参数：
        text (str): 待检测的字符串。
    
    返回：
        bool: 如果包含中文字符则返回 True，否则返回 False。
    """
    # 匹配任意中文字符（Unicode 范围：\u4e00-\u9fff）
    return bool(re.search(r'[\u4e00-\u9fff]', text))




if __name__ == '__main__':
    # res = contains_chinese("已知关于 x 的三次多项式$f(x)$除以 $x^{2}-1$ 时，余式为 $2x-5$ ，除以 $x^{2}-4$ 时余式是 $-3x+4$ ，求 $f(x)$ 除以 $(x-1)^{2}$ 的余式.\n\n")
    # print(res)
    client = VLLMClient(base_url='http://127.0.0.1:8000/v1', api_key='token-123456', model='./pretrained_models/MiniMax-M2.1/', temperature=1.0, top_p=1.0, top_k=50, max_tokens=128, seed=None)
    print("初始化完成")
    messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "你是什么模型?"}
            ]

    output = client.chat(messages)
    print(output)


