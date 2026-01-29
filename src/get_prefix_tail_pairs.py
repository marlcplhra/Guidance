import os
# os.environ["http_proxy"] = "http://127.0.0.1:1234"
# os.environ["https_proxy"] = "http://127.0.0.1:1234"
import json
import argparse
import re
import time
import threading
from typing import List, Dict, Any, Set
from tqdm import tqdm
import concurrent.futures
import nltk
from nltk.tokenize.punkt import PunktSentenceTokenizer
from openai import OpenAI

# --------------------------
# Constants / prompt config
# --------------------------

TUPLE_DELIM = "<|t|>"
COMPLETION_TOKEN = "<|end|>"
API_KEY = "your api key" 
BASE_URL = "base url for qwen-max"
model_name = "qwen-max"

GLOBAL_CLIENT = OpenAI(
    api_key=API_KEY, 
    base_url=BASE_URL
)

FILE_LOCK = threading.Lock()
PROGRESS_LOCK = threading.Lock()

def build_system_prompt(language: str = "English") -> str:
    return f"""
You are an advanced Information Extraction Expert. Your task is to extract precise (Prefix, Tail) pairs from the text, focusing on factual information (Entities, Numbers, Metrics).

**Core Definitions**
1. **Tail (Entity2)**: The core value, object, named entity, or metric. 
   - MUST be a specific noun phrase, number (with unit), date, or proper noun.
   - AVOID adjectives, vague descriptions, or long clauses.
2. **Prefix (Entity1 + Relation)**: The context that uniquely leads to the Tail. 
   - MUST include the **Subject** and the **Verb/Attribute**.
   - **Crucial**: If the subject is omitted in the text (e.g., in a second clause), you MUST recover and include the subject in the prefix.

**Extraction Logic**
1. **Identify the Fact**: Look for "Who did What" or "What is Value".
2. **Split**:
   - `Subject + Verb` -> **Prefix**
   - `Object / Value` -> **Tail**
3. **Contextualize**: If a clause says "...and increased by 20%", the prefix must be "[Subject] increased by", not just "increased by".
4. **Filter**: If a sentence contains only qualitative descriptions (e.g., "It is a fast development year") with no specific entities or numbers, output nothing.

**Output Format**
- Each pair on a new line: `prefix{TUPLE_DELIM}tail`
- If no facts are found, output nothing.
- End with: {COMPLETION_TOKEN}
"""

def build_user_prompt(sentence: str) -> str:
    return f"""Extract prefix-tail pairs from the sentence below following the system rules.

Sentence:
\"\"\"{sentence}\"\"\"
"""

# --------------------------
# Sentence splitter
# --------------------------

def text_split_by_punctuation(original_text: str, return_dict: bool = False):
    text = original_text
    if not text:
        return []
        
    custom_sent_tokenizer = PunktSentenceTokenizer()
    punctuations = r"([。；！？])"

    separated = custom_sent_tokenizer.tokenize(text)
    separated = sum([re.split(punctuations, s) for s in separated], [])

    for i in range(1, len(separated)):
        if re.match(punctuations, separated[i]):
            separated[i - 1] += separated[i]
            separated[i] = ''

    separated = [s for s in separated if s != ""]
    if len(separated) == 1:
        separated = original_text.split('\n\n')

    separated = [s.strip() for s in separated if s.strip() != ""]

    if not return_dict:
        return separated
    else:
        pos = 0
        res = []
        for i, sent in enumerate(separated):
            st = original_text.find(sent, pos)
            if st == -1:
                st = original_text.find(sent)
            if st == -1:
                st = pos
                
            ed = st + len(sent)
            res.append(
                {
                    'c_idx': i,
                    'content': sent,
                    'start_idx': st,
                    'end_idx': ed,
                }
            )
            pos = ed
        return res

# --------------------------
# Functions
# --------------------------

def load_input_json(file_path: str) -> List[Dict[str, Any]]:
    print(f"Loading input file: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def truncate_by_chars(s: str, max_chars: int) -> str:
    if max_chars is None or len(s) <= max_chars:
        return s
    return s[:max_chars]


def gpt_api_call(system_prompt: str, user_prompt: str, retries: int = 3) -> str:
    # client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    for attempt in range(retries):
        try:
            response = GLOBAL_CLIENT.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=256,
                temperature=0.0,
                stop=[COMPLETION_TOKEN],
                timeout=30
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Attempt {attempt+1}/{retries} failed: {e}")
            if attempt < retries - 1:
                time.sleep(2 ** attempt) 
                continue
            else:
                return ""
    return ""


def parse_prefix_tail_pairs_from_text(text: str, tuple_delim: str = TUPLE_DELIM, completion_token: str = COMPLETION_TOKEN) -> List[Dict[str, str]]:
    pairs = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line: continue
        if completion_token in line: break

        if tuple_delim in line:
            parts = line.split(tuple_delim)
            if len(parts) >= 2:
                prefix = parts[0].strip()
                tail = parts[1].strip()
                if prefix and tail:
                    pairs.append({"prefix": prefix, "tail": tail})
    return pairs

def load_completed_ids(progress_file: str) -> set:
    completed_ids = set()
    if os.path.exists(progress_file):
        with open(progress_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        completed_ids.add(int(line))
                    except ValueError:
                        completed_ids.add(line)
    return completed_ids

def mark_id_as_complete(idx: Any, progress_file: str):
    with PROGRESS_LOCK:
        with open(progress_file, "a", encoding="utf-8") as f:
            f.write(f"{idx}\n")

def process_single_sample(ex: Dict[str, Any], output_file: str, progress_file: str, sent_char_limit: int = 2000) -> int:
    query = ex.get("query", "")
    context = ex.get("context", "") or ""
    language = ex.get("language", "zh")
    idx_val = ex.get("idx", None)
    
    sent_infos = text_split_by_punctuation(context, return_dict=True)

    seen_local = set()
    local_pairs_count = 0

    try:
        for sent_info in sent_infos:
            sent_id = sent_info["c_idx"]
            sent_text_full = sent_info["content"].strip()
            if not sent_text_full:
                continue

            sent_text_cut = truncate_by_chars(sent_text_full, sent_char_limit)

            system_prompt = build_system_prompt(language=language)
            user_prompt = build_user_prompt(sent_text_cut)
            
            api_output = gpt_api_call(system_prompt, user_prompt)
            pairs = parse_prefix_tail_pairs_from_text(api_output)
            
            if pairs:
                with FILE_LOCK:
                    with open(output_file, "a", encoding="utf-8") as fout:
                        for pair in pairs:
                            prefix = pair.get("prefix", "")
                            tail = pair.get("tail", "")
                            
                            key = (prefix, tail)
                            if key in seen_local:
                                continue
                            seen_local.add(key)

                            pair_obj = {
                                "idx": idx_val,
                                "query": query,
                                "sentence_id": sent_id,
                                "sentence_text": sent_text_full,
                                "prefix": prefix,
                                "tail": tail,
                                "language": language,
                            }
                            fout.write(json.dumps(pair_obj, ensure_ascii=False) + "\n")
                            local_pairs_count += 1
        
        mark_id_as_complete(idx_val, progress_file)
        
    except Exception as e:
        print(f"Error processing idx {idx_val}: {e}")
        raise e 

    return local_pairs_count

def process_dataset(samples: List[Dict[str, Any]], output_file: str, progress_file: str, completed_ids: Set[Any]):
    todos = [ex for ex in samples if ex.get("idx") not in completed_ids]
    
    print(f"Total samples: {len(samples)}")
    print(f"Already completed (all sentences): {len(completed_ids)}")
    print(f"Remaining to process: {len(todos)}")

    if not todos:
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        future_to_idx = {
            executor.submit(process_single_sample, ex, output_file, progress_file): ex.get("idx") 
            for ex in todos
        }
        
        for future in tqdm(concurrent.futures.as_completed(future_to_idx), total=len(todos), desc="Processing"):
            try:
                future.result()
            except Exception as exc:
                idx = future_to_idx[future]
                print(f"Generated exception for idx {idx}: {exc}")

# --------------------------
# CLI
# --------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract prefix-tail pairs from context fields in a JSON dataset using API."
    )
    parser.add_argument("--input", type=str, required=True, help="Input JSON file.")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file.")
    parser.add_argument("--processed", type=str, default=None, help="File to store completed IDs.")
    
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found")
        return

    progress_file = args.processed if args.processed else args.output.rsplit('.', 1)[0] + ".completed_ids"

    # Load input data
    data_samples = load_input_json(args.input)

    completed_ids = load_completed_ids(progress_file)

    process_dataset(
        samples=data_samples,
        output_file=args.output,
        progress_file=progress_file,
        completed_ids=completed_ids
    )
    
    print("Post-processing: Reading output file to dedup and sort...")
    
    raw_lines = []
    if os.path.exists(args.output):
        with open(args.output, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    raw_lines.append(json.loads(line))
    
    unique_data = {}
    for item in raw_lines:
        key = (item['idx'], item['sentence_id'], item['prefix'], item['tail'])
        unique_data[key] = item
    
    final_data = list(unique_data.values())

    final_data.sort(key=lambda x: x['idx'])
    
    # 写回原文件
    print(f"Writing {len(final_data)} unique records back to {args.output}...")
    with open(args.output, 'w', encoding='utf-8') as f:
        for item in final_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print("Done.")

if __name__ == "__main__":
    main()