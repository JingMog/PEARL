"""
离线知识点提取脚本

该脚本用于从题目数据集中离线提取知识点，生成知识图谱，
以便在后续RL训练的rollout过程中直接使用，减少耗时。

输出格式:
{
    "id": "题目ID",
    "question": "题目内容",
    "knowledge_graph": {
        "nodes": [
            {
                "name": "知识点名称",
                "mastery_level": "Good",  # 可选值: "Good", "Fair", "Poor"
                "description": "知识点的详细描述"
            }
        ],
        "edges": [
            {
                "source": "知识点A",
                "target": "知识点B",
                "relation": "Prerequisite-of"  # 可选值: "Prerequisite-of", "Used_for", "Hyponym-of", "Part-of"
            }
        ]
    }
}

使用方法:
python extract_knowledge_offline.py \
    --dataset_path /path/to/dataset.json \
    --output_path /path/to/output.jsonl \
    --model_path /path/to/model \
    --model_url http://localhost:8000/v1 \
    --num_workers 4
"""

import os
import sys
import json
import re
import argparse
import logging
import warnings
from typing import List, Dict, Any, Optional
from tqdm import tqdm
from multiprocessing import Manager, Pool
from collections import defaultdict
from datetime import datetime
import html
import requests
import numpy as np

from transformers import AutoTokenizer

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import prompts from both Chinese and English versions
try:
    from agent.prompt import student_simulator_prompt as cn_prompt
    from agent.prompt_en import student_simulator_prompt as en_prompt
except ImportError:
    logger.warning("Failed to import prompt modules. Using default prompts.")
    cn_prompt = None
    en_prompt = None


# ========================= Utility Functions =========================
def detect_language(text: str) -> str:
    """
    Detect if the text is primarily Chinese or English.

    Args:
        text: Input text to detect

    Returns:
        'zh' for Chinese, 'en' for English
    """
    if not text:
        return 'en'

    # Count Chinese characters (CJK Unified Ideographs)
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    # Count English letters
    english_chars = len(re.findall(r'[a-zA-Z]', text))

    # If more than 30% of characters are Chinese, consider it Chinese
    total_chars = len(text.strip())
    if total_chars == 0:
        return 'en'

    chinese_ratio = chinese_chars / total_chars

    # Return 'zh' if Chinese ratio is significant, otherwise 'en'
    return 'zh' if chinese_ratio > 0.3 else 'en'


def clean_str(input_str: Any) -> str:
    """Clean an input string by removing HTML escapes and control characters."""
    if not isinstance(input_str, str):
        return input_str
    result = html.unescape(input_str.strip())
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", "", result)


def split_string_by_multi_markers(content: str, markers: List[str]) -> List[str]:
    """Split a string by multiple markers."""
    if not markers:
        return [content]
    results = re.split("|".join(re.escape(marker) for marker in markers), content)
    return [r.strip() for r in results if r.strip()]


def is_float_regex(value: str) -> bool:
    """Check if a string is a valid float."""
    return bool(re.match(r"^[-+]?[0-9]*\.?[0-9]+$", value))


def handle_single_entity_extraction(record_attributes: List[str]) -> Optional[Dict]:
    """Parse a single entity from extraction output."""
    if len(record_attributes) < 3 or record_attributes[0] != '"entity"':
        return None
    entity_name = clean_str(record_attributes[1].upper())
    if not entity_name.strip():
        return None
    entity_description = clean_str(record_attributes[2])
    return dict(
        entity_name=entity_name,
        description=entity_description,
    )


def handle_single_relationship_extraction(record_attributes: List[str]) -> Optional[Dict]:
    """Parse a single relationship from extraction output."""
    if len(record_attributes) < 5 or record_attributes[0] != '"relationship"':
        return None
    source = clean_str(record_attributes[1].upper())
    target = clean_str(record_attributes[2].upper())
    relation_type = clean_str(record_attributes[3])
    edge_description = clean_str(record_attributes[4]) if len(record_attributes) > 4 else ""
    weight = float(record_attributes[-1]) if is_float_regex(record_attributes[-1]) else 1.0
    return dict(
        src_id=source,
        tgt_id=target,
        relation=relation_type,
        description=edge_description,
        weight=weight,
    )


# ========================= Prompts (Fallback) =========================
# These are fallback prompts if the import fails
# The actual prompts should be loaded from agent/prompt.py and agent/prompt_en.py

TUPLE_DELIMITER = "<|>"
RECORD_DELIMITER = "##"
COMPLETION_DELIMITER = "<|COMPLETE|>"


# ========================= LLM Client =========================
class LLMClient:
    """Simple LLM client for vLLM API."""

    def __init__(self, model_url: str, model_name: str, api_key: str = "token-123456",
                 temperature: float = 0.7, top_p: float = 0.9, top_k: int = 50,
                 max_tokens: int = 4096):
        self.model_url = model_url
        self.model_name = model_name
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    def chat(self, messages: List[Dict[str, str]]) -> str:
        """Send chat request to LLM."""
        try:
            input_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            input_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        data = {
            "model": self.model_name,
            "prompt": input_text,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "include_stop_str_in_output": True,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}

        try:
            res = requests.post(f"{self.model_url}/completions", headers=headers, json=data, timeout=120)
            output = res.json()["choices"][0]
            return output["text"]
        except Exception as e:
            logger.error(f"LLM request failed: {e}")
            raise


# ========================= Knowledge Extractor =========================
class KnowledgeExtractor:
    """Extract knowledge graph from questions."""

    def __init__(self, llm: LLMClient, language: str = 'auto'):
        """
        Initialize the knowledge extractor.

        Args:
            llm: LLM client for inference
            language: Language mode - 'auto', 'zh', or 'en'
        """
        self.llm = llm
        self.language = language

    def _get_prompts(self, detected_lang: str):
        """
        Get the appropriate prompts based on language.

        Args:
            detected_lang: Detected language ('zh' or 'en')

        Returns:
            Tuple of (knowledge_extractor_prompt, get_library_template)
        """
        if detected_lang == 'zh' and cn_prompt is not None:
            return (
                cn_prompt.get('knowledge_extrator', ''),
                cn_prompt.get('get_library', '')
            )
        elif detected_lang == 'en' and en_prompt is not None:
            return (
                en_prompt.get('knowledge_extrator', ''),
                en_prompt.get('get_library', '')
            )
        else:
            # Fallback to Chinese prompts if available
            if cn_prompt is not None:
                return (
                    cn_prompt.get('knowledge_extrator', ''),
                    cn_prompt.get('get_library', '')
                )
            else:
                logger.error("No prompts available. Please check prompt imports.")
                raise ValueError("Prompts not loaded properly")

    def extract(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract knowledge graph from a single question item.

        Args:
            item: Dict containing question, answer, solution, difficulties

        Returns:
            Dict with knowledge_graph in the required format
        """
        # Get question text for language detection
        question_text = item.get("question", item.get("content", ""))

        # Detect language
        if self.language == 'auto':
            detected_lang = detect_language(question_text)
            logger.debug(f"Auto-detected language: {detected_lang}")
        else:
            detected_lang = self.language

        # Get appropriate prompts
        knowledge_extractor_prompt, get_library_template = self._get_prompts(detected_lang)

        # Build input text
        input_info = get_library_template.format(
            question=question_text,
            difficulties=item.get("difficulties", ""),
            answer=item.get("answer", item.get("ground_truth", "")),
            solution=item.get("solution", item.get("analysis", ""))
        )
        input_text = knowledge_extractor_prompt.format(input_text=input_info)

        # Call LLM
        messages = [{"role": "user", "content": input_text}]
        response = self.llm.chat(messages)

        # Parse response
        knowledge_graph = self._parse_response(response)

        # Add language info to result
        knowledge_graph['language'] = detected_lang

        return knowledge_graph

    def _parse_response(self, response: str) -> Dict[str, Any]:
        """Parse LLM response into knowledge graph format."""
        records = split_string_by_multi_markers(
            response,
            [RECORD_DELIMITER, COMPLETION_DELIMITER],
        )

        maybe_nodes = defaultdict(list)
        maybe_edges = defaultdict(list)

        for record in records:
            record_match = re.search(r"\((.*)\)", record)
            if record_match is None:
                continue
            record_content = record_match.group(1)
            record_attributes = split_string_by_multi_markers(
                record_content, [TUPLE_DELIMITER]
            )

            # Try to parse as entity
            entity = handle_single_entity_extraction(record_attributes)
            if entity is not None:
                maybe_nodes[entity["entity_name"]].append(entity)
                continue

            # Try to parse as relationship
            relation = handle_single_relationship_extraction(record_attributes)
            if relation is not None:
                maybe_edges[(relation["src_id"], relation["tgt_id"])].append(relation)

        # Build knowledge graph in required format
        nodes = []
        node_names = set()
        for node_group in maybe_nodes.values():
            for node in node_group:
                if not node.get("description"):
                    continue
                if node["entity_name"] == "":
                    continue
                if node["entity_name"] in node_names:
                    continue
                node_names.add(node["entity_name"])
                nodes.append({
                    "name": node["entity_name"],
                    "mastery_level": "Fair",  # Default mastery level, will be randomized during RL
                    "description": node.get("description", "")
                })

        edges = []
        edge_set = set()
        for edge_group in maybe_edges.values():
            for edge in edge_group:
                if edge["src_id"] == "" or edge["tgt_id"] == "":
                    continue
                edge_key = (edge["src_id"], edge["tgt_id"])
                if edge_key in edge_set:
                    continue
                edge_set.add(edge_key)

                # Normalize relation type
                relation = edge.get("relation", "")
                valid_relations = ["Prerequisite-of", "Used_for", "Hyponym-of", "Part-of"]
                if relation not in valid_relations:
                    # Try to match
                    relation_lower = relation.lower().replace("_", "-")
                    for vr in valid_relations:
                        if vr.lower() in relation_lower or relation_lower in vr.lower():
                            relation = vr
                            break
                    else:
                        relation = "Used_for"  # Default

                edges.append({
                    "source": edge["src_id"],
                    "target": edge["tgt_id"],
                    "relation": relation
                })

        return {
            "nodes": nodes,
            "edges": edges
        }


# ========================= Worker Functions =========================
def process_single_item(params: Dict[str, Any], args, records_queue, records_queue_lock) -> None:
    """Process a single item to extract knowledge graph."""
    item = params["item"]
    item_id = params["item_id"]
    llm = params["llm"]
    language = params.get("language", "auto")
    worker_id = params.get("worker_id", 0)

    try:
        extractor = KnowledgeExtractor(llm, language=language)
        knowledge_graph = extractor.extract(item)

        # Build output
        result = {
            "id": item.get("id", item_id),
            "question": item.get("question", item.get("content", "")),
            "answer": item.get("answer", item.get("ground_truth", "")),
            "knowledge_graph": knowledge_graph
        }

        # Copy other fields
        for key in ["subject", "difficulties", "solution", "analysis"]:
            if key in item:
                result[key] = item[key]

        # Save result to worker-specific file to avoid file conflicts
        save_path = os.path.join(args.output_dir, f"knowledge_graph_results_worker_{worker_id}.jsonl")
        with open(save_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    except Exception as e:
        logger.error(f"Error processing item {item_id}: {e}")
        # Save error record to worker-specific file
        error_path = os.path.join(args.output_dir, f"extraction_errors_worker_{worker_id}.jsonl")
        with open(error_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "id": item.get("id", item_id),
                "error": str(e)
            }, ensure_ascii=False) + "\n")

    if records_queue_lock is not None:
        with records_queue_lock:
            records_queue.put(1)


def try_process_single_item(params, args, records_queue, records_queue_lock):
    """Wrapper with exception handling."""
    try:
        process_single_item(params, args, records_queue, records_queue_lock)
    except Exception as e:
        logger.error(f"Error: {e}")
    if records_queue_lock is not None:
        with records_queue_lock:
            records_queue.put(1)


# ========================= Main Function =========================
def load_existing_ids(output_dir: str) -> set:
    """Load IDs of already processed items."""
    existing_ids = set()
    result_file = os.path.join(output_dir, "knowledge_graph_results.jsonl")

    if os.path.exists(result_file):
        with open(result_file, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                    existing_ids.add(str(item.get("id", "")))
                except:
                    continue

    return existing_ids


def merge_worker_files(output_dir: str, num_workers: int) -> None:
    """Merge worker-specific result files into single output file."""
    final_result_path = os.path.join(output_dir, "knowledge_graph_results.jsonl")
    final_error_path = os.path.join(output_dir, "extraction_errors.jsonl")

    total_results = 0
    total_errors = 0

    # Merge result files
    with open(final_result_path, "w", encoding="utf-8") as out_f:
        for worker_id in range(num_workers):
            worker_file = os.path.join(output_dir, f"knowledge_graph_results_worker_{worker_id}.jsonl")
            if os.path.exists(worker_file):
                with open(worker_file, "r", encoding="utf-8") as in_f:
                    for line in in_f:
                        out_f.write(line)
                        total_results += 1
                # Remove worker file after merging
                os.remove(worker_file)
                logger.info(f"Merged worker {worker_id} results")

    # Merge error files
    with open(final_error_path, "w", encoding="utf-8") as out_f:
        for worker_id in range(num_workers):
            error_file = os.path.join(output_dir, f"extraction_errors_worker_{worker_id}.jsonl")
            if os.path.exists(error_file):
                with open(error_file, "r", encoding="utf-8") as in_f:
                    for line in in_f:
                        out_f.write(line)
                        total_errors += 1
                # Remove worker file after merging
                os.remove(error_file)

    logger.info(f"Merged {total_results} successful results and {total_errors} errors")



def main(args):
    """Main function for knowledge extraction."""
    # Create output directory
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)

    # Log language mode
    logger.info(f"Language mode: {args.language}")
    if args.language == 'auto':
        logger.info("Language will be automatically detected for each question")

    # Load dataset
    logger.info(f"Loading dataset from {args.dataset_path}")
    if args.dataset_path.endswith(".jsonl"):
        dataset = []
        with open(args.dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                dataset.append(json.loads(line))
    else:
        dataset = json.load(open(args.dataset_path, encoding="utf-8"))

    logger.info(f"Loaded {len(dataset)} items")

    # Filter already processed items if continue mode
    if args.continue_extraction:
        existing_ids = load_existing_ids(args.output_dir)
        logger.info(f"Found {len(existing_ids)} already processed items")
        dataset = [item for item in dataset if str(item.get("id", "")) not in existing_ids]
        logger.info(f"Remaining {len(dataset)} items to process")

    if len(dataset) == 0:
        logger.info("No items to process")
        return

    # dataset = dataset[:10]

    # Initialize LLM client
    llm = LLMClient(
        model_url=args.model_url,
        model_name=args.model_path,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
    )

    # Process items
    manager = Manager()
    records_queue = manager.Queue()
    records_queue_lock = manager.Lock()

    if args.num_workers <= 1:
        # Single process mode
        for idx, item in enumerate(tqdm(dataset, desc="Extracting knowledge")):
            params = {
                "item": item,
                "item_id": idx,
                "llm": llm,
                "language": args.language,
                "worker_id": 0,
            }
            process_single_item(params, args, records_queue, records_queue_lock)
    else:
        # Multi-process mode
        all_tasks = []
        for idx, item in enumerate(dataset):
            # Assign worker_id based on task distribution
            worker_id = idx % args.num_workers
            params = {
                "item": item,
                "item_id": idx,
                "llm": llm,
                "language": args.language,
                "worker_id": worker_id,
            }
            all_tasks.append((params, args, records_queue, records_queue_lock))

        def print_error(error):
            logger.error(f"Pool error: {error}")

        pool = Pool(args.num_workers)
        pool.starmap_async(try_process_single_item, all_tasks, error_callback=print_error)
        pool.close()

        # Progress tracking
        tq = tqdm(total=len(all_tasks), desc="Extracting knowledge")
        count = 0
        from six.moves import queue as queue_module
        while count < len(all_tasks):
            try:
                records_queue.get_nowait()
                count += 1
                tq.update(1)
            except queue_module.Empty:
                continue

        pool.join()
        tq.close()

    # Merge all worker files into final output
    logger.info("Merging worker results...")
    merge_worker_files(args.output_dir, args.num_workers)
    logger.info(f"Knowledge extraction completed. Results saved to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline knowledge extraction for RL training")

    # Data paths
    parser.add_argument("--dataset_path", type=str, default="./dataset/Teacher_RM_train_data/query/xiaochu_[open_math]_[purchase]_[kouti_qieti]_[search_source]_[GSM8k]_[junior_data]_[primary_data].json", help="Path to input dataset (json or jsonl)")
    parser.add_argument("--output_dir", type=str, default="./experiment/Agent_infer/knowledge_extract/debug/", help="Directory to save extraction results")

    # Model settings
    parser.add_argument("--model_path", type=str, default="./pretrained_models/Qwen3-32B/",help="Path to model for tokenizer")
    parser.add_argument("--model_url", type=str, default="http://localhost:9855/v1", help="vLLM server URL")

    # Generation settings
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--max_tokens", type=int, default=8192)

    # Processing settings
    parser.add_argument("--num_workers", type=int, default=1,
                        help="Number of parallel workers")
    parser.add_argument("--continue_extraction", action="store_true",
                        help="Continue from previous extraction, skip already processed items")
    parser.add_argument("--language", type=str, default="auto", choices=["auto", "zh", "en"],
                        help="Language mode: 'auto' for automatic detection, 'zh' for Chinese, 'en' for English")

    args = parser.parse_args()
    main(args)
