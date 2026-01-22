# qa_from_long_context.py
import json, jsonlines
import time
from datetime import datetime
import os
import argparse
from typing import List, Dict, Optional, Tuple, Any, Set
from tqdm import tqdm
from openai import OpenAI
import torch
import re
import traceback
import random
import logging
import numpy as np
from collections import defaultdict
# from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import AutoTokenizer, BitsAndBytesConfig
from longcite_modeling_llama import LlamaForCausalLM as AutoModelForCausalLM
from nltk.tokenize.punkt import PunktSentenceTokenizer

from transformers import LogitsProcessor, LogitsProcessorList
# 引入 FlagReranker
from FlagEmbedding import FlagReranker
from sentence_transformers import SentenceTransformer

# from type_analyzer import HeadConsistencyChecker, StanzaTokenTypeChecker
# from type_analyzer import SemanticCategoryChecker, PrefixAnchorValidator
from type_analyzer import SemanticCategoryChecker, FastPrefixValidator
# from type_analyzer import TypeChecker

# 设置随机种子
torch.manual_seed(0)
random.seed(0)
torch.cuda.manual_seed_all(0)

max_memory = {
    0: "40GiB",
    1: "40GiB",
    2: "40GiB",
    # 3: "40GiB",
}

DEBUG = False
debug_file = "./debug.txt"

logging.basicConfig(
    filename='prefix_validation.log',
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    encoding='utf-8',
    filemode='w'
)


embedder = {}
embedder['en'] = SentenceTransformer("/data/zhanyirui/LLM/bge-base-en-v1.5")
embedder['zh'] = SentenceTransformer("/data/zhanyirui/LLM/bge-base-zh-v1.5")


# --------------------------
# Constants / prompt config
# --------------------------
COMPLETION_TOKEN = "<|end|>"


def load_input_json(file_path: str) -> List[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def load_model(model_path):
    print(f"Loading LLM: {model_path}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_storage=torch.uint8,
        bnb_4bit_use_double_quant=False,
    )
        
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        device_map="auto", 
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        quantization_config=quant_config, 
        attn_implementation="flash_attention_2",
        max_memory=max_memory)

    model.config.pad_token_id = tokenizer.pad_token_id
    
    model.eval()    
    return model, tokenizer


def build_full_prompt(context, question, language):
    sents = text_split_by_punctuation(context, return_dict=True)
    splited_context = ""
    for i, s in enumerate(sents):
        st, ed = s['start_idx'], s['end_idx']
        assert s['content'] == context[st:ed], s
        ed = sents[i+1]['start_idx'] if i < len(sents)-1 else len(context)
        sents[i] = {
            'content': context[st:ed],
            'start': st,
            'end': ed,
            'c_idx': s['c_idx'],
        }
        splited_context += f"<C{i}>"+context[st:ed]
    prompt = '''Please answer the user's question based on the following document. When a sentence S in your response uses information from some chunks in the document (i.e., <C{s1}>-<C_{e1}>, <C{s2}>-<C{e2}>, ...), please append these chunk numbers to S in the format "<statement>{S}<cite>[{s1}-{e1}][{s2}-{e2}]...</cite></statement>". You must answer in the same language as the user's question.\n\n[Document Start]\n%s\n[Document End]\n\n%s''' % (splited_context, question)
    return prompt, sents, splited_context


def merge_and_sort_indices(indices):
    """
    辅助函数：去重并合并连续区间
    输入: [1, 2, 3, 5, 1]
    输出: [(1, 3), (5, 5)]
    """
    if not indices:
        return []
    
    # 1. 去重并排序
    distinct_indices = sorted(list(set(indices)))
    
    merged = []
    if not distinct_indices:
        return merged

    # 2. 合并连续区间
    start = distinct_indices[0]
    end = distinct_indices[0]

    for i in range(1, len(distinct_indices)):
        idx = distinct_indices[i]
        if idx == end + 1:
            # 如果是连续的，延长当前区间
            end = idx
        else:
            # 如果不连续，保存当前区间，开始新区间
            merged.append((start, end))
            start = idx
            end = idx
    
    # 添加最后一个区间
    merged.append((start, end))
    return merged


def get_citations(statement, sents, extra_indices=None):
    if extra_indices is None:
        extra_indices = []

    # 1. 从文本中提取现有的引用范围 [x-y]
    c_texts = re.findall(r'<cite>(.*?)</cite>', statement, re.DOTALL)
    spans = sum([re.findall(r"\[([0-9]+\-[0-9]+)\]", c_text, re.DOTALL) for c_text in c_texts], [])
    
    # 清除原文中的标签，保留纯文本
    statement = re.sub(r'<cite>(.*?)</cite>', '', statement, flags=re.DOTALL)

    # 2. 将文本引用解析为具体的句子索引集合
    all_indices = []
    
    # 处理文本中的 [st-ed]
    for s in spans:
        try:
            st, ed = [int(x) for x in s.split('-')]
            # 展开区间 [1-3] -> 1, 2, 3
            all_indices.extend(range(st, ed + 1))
        except:
            continue
            
    # 3. 加入外部补充的 citation 编号
    all_indices.extend(extra_indices)

    # 4. 过滤越界索引 (防止引用不存在的句子)
    max_sent_idx = len(sents) - 1
    valid_indices = [x for x in all_indices if 0 <= x <= max_sent_idx]

    # 5. 核心步骤：去重 + 合并连续区间
    merged_ranges = merge_and_sort_indices(valid_indices)

    # 6. 构建最终的 Citation 字典对象
    final_citations = []
    for st, ed in merged_ranges:
        final_citations.append({
            "start_sentence_idx": st,
            "end_sentence_idx": ed,
            "start_char_idx": sents[st]['start'],
            "end_char_idx": sents[ed]['end'],
            # 引用内容是区间内所有句子内容的拼接
            'cite': ''.join([x['content'] for x in sents[st:ed+1]]),
        })

    # 返回清理后的文本和前3个引用（根据原代码逻辑保留切片，可按需去掉切片）
    return statement, final_citations[:3]


def postprocess(answer, sents, splited_context, added_citations=None):
    """
    added_citations: Dict[int, List[int]] 
    例如: {0: [1, 2], 3: [5]} 表示第0句statement增加引用1和2
    """
    if added_citations is None:
        added_citations = {}

    res = []
    pos = 0
    new_answer = ""
    
    # 用来追踪当前处理的是第几个 statement，以便从 added_citations 查找
    stmt_index_counter = 0 

    while True:
        st = answer.find("<statement>", pos)
        if st == -1:
            st = len(answer)
        ed = answer.find("</statement>", st)
        
        # === 处理 <statement> 标签之前的文本 ===
        # 原逻辑：如果标签前的文本过长，也被视为一个 statement
        statement_text_before = answer[pos:st]
        
        if len(statement_text_before.strip()) > 5:
            # 这是一个隐式的 statement
            current_added = added_citations.get(stmt_index_counter, [])
            
            # 即使没有文本里的 cite 标签，也可以加 added_citations
            clean_stmt, citations = get_citations(statement_text_before, sents, current_added)
            
            # 构建引用字符串 [1-2][4-4]
            c_str = ''.join(['[{}-{}]'.format(c['start_sentence_idx'], c['end_sentence_idx']) for c in citations])
            
            res.append({
                "statement": clean_stmt,
                "citation": citations
            })
            new_answer += f"<statement>{clean_stmt}<cite>{c_str}</cite></statement>"
            stmt_index_counter += 1
        else:
            # 文本太短，直接拼回去，不视为 statement
            res.append({
                "statement": statement_text_before,
                "citation": None,
            })
            new_answer += statement_text_before
        
        if ed == -1:
            break

        # === 处理 <statement>...</statement> 内部 ===
        statement_content = answer[st+len("<statement>"):ed]
        
        if len(statement_content.strip()) > 0:
            current_added = added_citations.get(stmt_index_counter, [])
            
            # 调用修改后的 get_citations，传入外部引用
            clean_stmt, citations = get_citations(statement_content, sents, current_added)
            
            res.append({
                "statement": clean_stmt,
                "citation": citations
            })
            
            c_str = ''.join(['[{}-{}]'.format(c['start_sentence_idx'], c['end_sentence_idx']) for c in citations])
            new_answer += f"<statement>{clean_stmt}<cite>{c_str}</cite></statement>"
            stmt_index_counter += 1
        else:
            # 空 statement
            res.append({
                "statement": statement_content,
                "citation": None,
            })
            new_answer += statement_content # 这里可能需要保留空标签，视需求而定，原逻辑是保留原始内容
            
        pos = ed + len("</statement>")
    
    return {
        "answer": new_answer.strip(),
        "statements_with_citations": [x for x in res if x['citation'] is not None],
        "splited_context": splited_context.strip(),
        "all_statements": res,
    }
       

def compress_int_list(nums):
    # 如果传入的是单个整数，直接返回（这里返回字符串，和下面保持一致）
    if isinstance(nums, int):
        return str(nums)
    
    # 正常处理列表的情况
    if not nums:
        return ""
    
    nums = sorted(set(nums))  # 去重并排序
    ranges = []
    
    start = prev = nums[0]
    
    for n in nums[1:]:
        if n == prev + 1:
            # 仍在连续区间内
            prev = n
        else:
            # 一个区间结束
            if start == prev:
                ranges.append(str(start))
            else:
                ranges.append(f"{start}-{prev}")
            start = prev = n
    
    # 处理最后一个区间
    if start == prev:
        ranges.append(str(start))
    else:
        ranges.append(f"{start}-{prev}")
    
    return ",".join(ranges)


def truncate_by_chars(s: str, max_chars: int) -> str:
    if max_chars is None or len(s) <= max_chars:
        return s
    return s[:max_chars]

def truncate_by_tokens(tokenizer, text: str, max_tokens: int):
    print("max tokens:", max_tokens)
    if max_tokens is None:
        return text
    ids = tokenizer.encode(text, add_special_tokens=False)
    print("context tokens:", len(ids))
    if len(ids) <= max_tokens:
        return text
    ids = ids[:max_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True)


def text_split_by_punctuation(original_text: str, return_dict: bool = False):
    """句子拆分逻辑"""
    text = original_text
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
            assert st != -1, sent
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
    

def truncate_from_middle(prompt, max_input_length=None, tokenizer=None):
    if max_input_length is None:
        return prompt
    else:
        assert tokenizer is not None
        tokenized_prompt = tokenizer.encode(prompt, add_special_tokens=False)
        if len(tokenized_prompt) > max_input_length:
            half = int(max_input_length/2)
            prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True)+tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)
        return prompt, len(tokenized_prompt)


def load_prefix_tail_index(prefix_tail_file: str, finished_indexes) -> Dict[int, List[Dict]]:
    """构建idx到prefix-tail pairs的索引"""
    index = defaultdict(list)  # 使用defaultdict，当键不存在时自动创建空列表
    # if os.path.exists(prefix_tail_file):
    with open(prefix_tail_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                pair_data = json.loads(line.strip())
                idx = pair_data.get("idx")
                # print(pair_data)
                # print(idx)
                if idx is not None:
                    
                    if idx in finished_indexes:
                        continue
                    
                    # 处理sentence_id字段，确保它是列表形式
                    sentence_id = pair_data.get("sentence_id", -1)
                    if isinstance(sentence_id, list):
                        # 如果已经是列表，直接使用
                        sentence_id_list = sentence_id
                    else:
                        # 如果是数字，转换为列表
                        sentence_id_list = [sentence_id] if sentence_id != -1 else []
                    index[idx].append({
                        "prefix": pair_data.get("prefix", ""),
                        "tail": pair_data.get("tail", ""),
                        "sentence_id": sentence_id_list,
                        "query": pair_data.get("query", "")  # 可选保存query
                    })
    return dict(index)  # 如果需要返回普通dict，可以转换一下


def init_prefix_tail_index(prefix_tail_file, extra_prefix_tail_file, s):
    prefix_tail_index = {}
    if prefix_tail_file:
        prefix_tail_index = load_prefix_tail_index(prefix_tail_file, s)
        print(f"Loaded prefix-tail pairs for {len(prefix_tail_index)} unique indices from {prefix_tail_file}")

    if extra_prefix_tail_file:
        extra_index = load_prefix_tail_index(extra_prefix_tail_file, s)
        print(f"Loaded prefix-tail pairs for {len(extra_index)} unique indices from {extra_prefix_tail_file}")
        for idx, pairs in extra_index.items():
            prefix_tail_index.setdefault(idx, []).extend(pairs)
        print(f"After merge, total unique indices in prefix-tail index: {len(prefix_tail_index)}")
    
    # 过滤逻辑 (保持不变)
    print("删除所有prefix长度小于等于2的条目")
    prefix_tail_index = {
        idx: [pair for pair in pairs if len(pair["prefix"].strip()) > 2]
        for idx, pairs in prefix_tail_index.items()
        if any(len(pair["prefix"].strip()) > 2 for pair in pairs)
    }
    
    print("删除所有引用句子数量超过5的条目")
    prefix_tail_index = {
        idx: [
            item for item in items 
            if not (isinstance(item.get("sentence_id"), list) and len(item["sentence_id"]) > 5)
        ]
        for idx, items in prefix_tail_index.items()
        if any(
            not (isinstance(item.get("sentence_id"), list) and len(item["sentence_id"]) > 5)
            for item in items
        )
    }
    
    print("Prefix tail pairs:", len(prefix_tail_index))
    return prefix_tail_index
    

# ==========================================
# 2. 融合后的生成器
# ==========================================
class SafeLongContextQAReplacer:
    def __init__(self, 
                 model, 
                 tokenizer, 
                 reranker, 
                 language='en',
                 device="cuda",
                 tail_len=20,
                 min_prefix_len=5):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.model = model
        self.tokenizer = tokenizer
        self.reranker = reranker
        
        self.language = language
        
        # 状态变量
        self.kv_cache = None
        self.generated_ids: List[int] = []
        self.prefix_tail_pairs: List[Dict] = []
        
        # 缓存避免重复匹配
        self.last_matched_idx = -1
        self.ignore_until_idx = -1
        
        self.terminators = [
            self.tokenizer.eos_token_id,
            128007
        ]
        
        self.tail_len = tail_len
        self.min_prefix_len = min_prefix_len

    def set_knowledge_pairs(self, pairs: List[Dict]):
        """
        设置当前文档/Context对应的 prefix-tail 对
        格式: [{"prefix": "...", "tail": "...", "sentence_id": ...}, ...]
        """
        self.prefix_tail_pairs = pairs
        # 预过滤：去掉太短的前缀
        self.prefix_tail_pairs = [p for p in pairs if len(p.get("prefix", "")) > 5]
        
        # 预计算 Embeddings
        self._precompute_prefix_embeddings()
        
    def _precompute_prefix_embeddings(self):
        if not self.prefix_tail_pairs:
            self.prefix_embeddings = None
            return
        prefixes = [pair["prefix"] for pair in self.prefix_tail_pairs]
        if self.language == 'en':
            prefixed_texts = [f"Represent this sentence for searching relevant passages: {prefix}" for prefix in prefixes]
        else:
            prefixed_texts = [f"为这个句子生成表示以用于检索相关文章：{prefix}" for prefix in prefixes]
        
        self.prefix_embeddings = embedder[self.language].encode(
            prefixed_texts, normalize_embeddings=True, batch_size=32
        )

    def _embed_text(self, text: str) -> np.ndarray:
        if self.language == 'en':
            prefixed_text = f"Represent this sentence for searching relevant passages: {text}"
        else:
            prefixed_text = f"为这个句子生成表示以用于检索相关文章：{text}"
        return embedder[self.language].encode([prefixed_text], normalize_embeddings=True)[0]

    def _trim_kv_cache(self, keep_length: int) -> Optional[Tuple]:
        """
        KV Cache 切片 (复用自代码2)
        """
        if self.kv_cache is None or keep_length <= 0:
            return None
            
        trimmed_kv_cache = []
        for layer_k, layer_v in self.kv_cache:
            # Check seq_len dimension (usually dim 2)
            current_seq_len = layer_k.shape[2]
            if keep_length < current_seq_len:
                new_k = layer_k[:, :, :keep_length, :]
                new_v = layer_v[:, :, :keep_length, :]
                trimmed_kv_cache.append((new_k, new_v))
            else:
                trimmed_kv_cache.append((layer_k, layer_v))
        return tuple(trimmed_kv_cache)

    def _generate_token_step(self, input_ids, past_key_values, use_cache=True):
        """
        单步生成，返回 (next_token_id, new_kv_cache)
        """
        if isinstance(input_ids, list):
            input_tensor = torch.tensor([input_ids], device=self.model.device)
        elif isinstance(input_ids, torch.Tensor):
            if input_ids.dim() == 1:
                input_tensor = input_ids.unsqueeze(0)  # [L] -> [1, L]
            elif input_ids.dim() == 2:
                input_tensor = input_ids
            else:
                raise ValueError(f"Unsupported input_ids dim: {input_ids.dim()}")
            input_tensor = input_tensor.to(self.model.device)
        else:
            raise TypeError(f"input_ids must be list or torch.Tensor, got {type(input_ids)}")

        # 简单的 Attention Mask 构建
        if past_key_values is not None:
            past_length = past_key_values[0][0].shape[2]
            total_len = past_length + len(input_ids)
        else:
            total_len = len(input_ids)
            
        attention_mask = torch.ones((1, total_len), device=self.model.device)
        
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_tensor,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                use_cache=use_cache
            )
        
        next_token_logits = outputs.logits[:, -1, :]
        next_token_id = torch.argmax(next_token_logits, dim=-1).item()
        return next_token_id, outputs.past_key_values
    
    def get_new_statement_prefix(self, text):
        if text.endswith('<cite'): return ''
        if text.endswith('</'): return ''
        if text.endswith('</cite'): return ''
        if text.endswith('</cite>'): return ''
        if text.endswith('cite><'): return ''
        if text.endswith('cite></'): return ''
        if text.endswith('</statement'): return ''
        if text.endswith('</statement>'): return ''
        if text.endswith('</statement><'): return ''
        if text.endswith('statement>\n<'): return ''
        if text.endswith('statement>\n\n<'): return ''
        if text.endswith('<statement'): return ''
        if text.endswith('<statement>'): return ''
        
        # parts = text.rsplit('<statement>', 1)
        # if len(parts) > 1:
        #     return parts[-1]
        # else:
        #     return text
        parts = text.rsplit('<statement>', 1)
        ret = parts[-1]
        
        ret = re.split(r'[.;!?。；！？……]', text)[-1]
        return ret

    def _find_best_match_reranker(self, current_output: str, threshold=0.8) -> Optional[Dict]:
        """
        使用 Reranker 寻找最佳匹配的前缀 (融合自代码1)
        """
        if not self.prefix_tail_pairs:
            return None, 0
        
        # current_tokens = self.tokenizer.encode(current_output, add_special_tokens=False)
        # if len(current_tokens) < self.min_prefix_len: return None, 0
        
        current_output = self.get_new_statement_prefix(current_output)
        
        current_tokens = self.tokenizer.encode(current_output, add_special_tokens=False)
        if len(current_tokens) < self.min_prefix_len: return None, 0

        # 构造 (Query, Candidate) 对
        pairs_input = [[current_output, p["prefix"]] for p in self.prefix_tail_pairs]
        
        # 计算分数
        scores = self.reranker.compute_score(
            pairs_input, 
            normalize=True,
            batch_size=16,
            max_length=512)
        if isinstance(scores, float): scores = [scores]
        
        best_idx = np.argmax(scores)
        best_score = scores[best_idx]
        
        if best_score > threshold:
            return self.prefix_tail_pairs[best_idx], best_score
        else:
            return None, best_score

    
    def _find_best_match_hybrid(self, current_output: str, top_k: int = 20, threshold: float = 0.8, prefix_valid_threshold = 0.4) -> Optional[Dict]:
    # def _find_best_match_hybrid(self, current_output: str, top_k: int = 20, threshold: float = 0.8, prefix_valid_threshold = 0) -> Optional[Dict]:
        """
        两阶段检索：Embedding 粗召回 TopK -> Reranker 精排 -> PrefixAnchorValidator 语义校验
        """
        # --- 0. 基础校验与预处理 ---
        if not self.prefix_tail_pairs or self.prefix_embeddings is None:
            return None, 0
        
        processed_query = self.get_new_statement_prefix(current_output)
        current_tokens = self.tokenizer.encode(processed_query, add_special_tokens=False)
        if len(current_tokens) < self.min_prefix_len: 
            return None, 0

        # --- 1. 粗召回 (Embedding Retrieval) ---
        current_embed = self._embed_text(processed_query).reshape(1, -1)
        similarities = np.dot(self.prefix_embeddings, current_embed.T).flatten()
        
        k = min(top_k, len(similarities))
        # 获取 Top K 索引
        top_indices = np.argsort(similarities)[::-1][:k]

        # --- 2. 候选构建与过滤 (Filtering) ---
        candidates_for_rerank = []
        candidate_indices_map = []  # 记录映射关系

        for idx in top_indices:
            pair = self.prefix_tail_pairs[idx]
            # Reranker通常输入 pair: [Query, Document]
            candidates_for_rerank.append([processed_query, pair["prefix"]])
            candidate_indices_map.append(idx)

        # --- 3. 精排 (Reranking) ---
        scores = self.reranker.compute_score(
            candidates_for_rerank, 
            normalize=True,
            batch_size=16,
            max_length=512
        )
        
        if isinstance(scores, float): 
            scores = [scores]

        # ================== 修改开始 ==================
        
        # --- 4. 排序 + 语义锚定校验 (Iterative Validation) ---
        
        # 这里不再直接取 argmax，而是获取从高分到低分的索引列表
        # np.argsort 返回升序，[::-1] 反转为降序
        sorted_rerank_indices = np.argsort(scores)[::-1]
        
        model_features = FastPrefixValidator.extract_features(processed_query)

        for rerank_idx in sorted_rerank_indices:
            score = scores[rerank_idx]
            
            # 1. 分数阈值硬截断 (Optimization)
            # 因为是降序排列，如果当前分数已经低于阈值，后面的肯定更低，直接退出循环
            if score < threshold:
                break
            
            # 2. 获取对应的原始数据
            original_idx = candidate_indices_map[rerank_idx]
            candidate_pair = self.prefix_tail_pairs[original_idx]
            candidate_prefix = candidate_pair["prefix"]
            
            if "processed_features" not in candidate_pair:
                # 如果没缓存，才被迫算一次 (并存回去)
                candidate_pair["processed_features"] = FastPrefixValidator.extract_features(candidate_prefix)
            
            ref_features = candidate_pair["processed_features"]
            
            prefix_score, is_semantically_aligned = FastPrefixValidator.fast_check(
                model_features=model_features,
                ref_features=ref_features,
                threshold=prefix_valid_threshold
            )

            # 3. 语义锚定校验 (Stanza Validation)
            # 只有当分数达标时，才动用比较昂贵的 Stanza 计算
            # model_prefix 传入处理后的 processed_query (当前的生成内容)
            # reference_prefix 传入数据库里的 candidate_prefix
            # prefix_score, is_semantically_aligned = PrefixAnchorValidator.is_prefix_aligned(
            #     reference_prefix=candidate_prefix,
            #     model_prefix=processed_query,
            #     threshold=prefix_valid_threshold # 建议给一个宽松的 Jaccard 阈值，把严格判定留给 NER
            # )
            
            if DEBUG:
                logging.info(
                    f"Prefix validation - "
                    f"reference_prefix: '{candidate_prefix}', "
                    f"model_prefix: '{processed_query}', "
                    f"threshold: {prefix_valid_threshold}, "
                    f"prefix_score: {prefix_score}, "
                    f"result: {is_semantically_aligned}"
                )

            if is_semantically_aligned:
                # 找到了！分数达标 且 语义逻辑一致
                print(f"✅ 命中: Score={score:.4f} | Prefix: {candidate_prefix[:20]}...")
                return candidate_pair, float(score)
            else:
                # 分数很高但语义/实体不对 (比如张冠李戴)，跳过，看下一个
                # print(f"🚫 拒绝: Score={score:.4f} 但语义不符 | {processed_query} vs {candidate_prefix}")
                continue

        # ================== 修改结束 ==================

        # 如果循环结束都没找到合适的，或者最高分都低于阈值
        return None, 0
    
    def _get_match_position_token_level(self, full_ids: List[int], prefix_text: str) -> int:
        """
        找到 prefix 在当前生成序列中的结束位置 (Token index)
        """
        # 这里做一个简化处理：将 IDs 解码成 text 找位置，然后再映射回 ID index
        # 注意：这在 Tokenizer 包含空格等特殊字符时可能不精确，但比纯 Token 匹配鲁棒
        full_text = self.tokenizer.decode(full_ids, skip_special_tokens=True)
        # 寻找 prefix 最后一次出现的位置
        idx = full_text.rfind(prefix_text)
        if idx == -1:
            # Fallback: 可能是 prefix 太长，尝试匹配后半部分
            short_prefix = prefix_text[-10:]
            idx = full_text.rfind(short_prefix)
            if idx == -1: return len(full_ids) # 没找到，不截断
            else:
                match_end_char = idx + len(short_prefix)
        else:
            match_end_char = idx + len(prefix_text)
            
        # 将 char position 映射回 token position
        # 这是一个估算，更精确的方法是重新 tokenize prefix
        # 为了高效，我们假设我们要在当前位置的附近
        return len(full_ids) # 默认返回当前位置，由外层逻辑决定回退多少


    def check_repeat(self, token_list1, token_list2, tail_len=5):
        """判断token_list1末尾一小段是否包含token_list2
        """
        if not token_list2:  # 空列表是任何列表的子列表
            return True
        len_b = len(token_list2)
        token_list1 = token_list1[-max(tail_len, len_b):]
        for i in range(len(token_list1) - len_b + 1):
            if token_list1[i:i+len_b] == token_list2:
                return True
        return False


    def generate(self, prompt: str, max_new_tokens=200, check_every=3, language='zh'):
        """
        主生成循环
        """
        # print(f"Prompt: {prompt[:50]}...")
        
        copy_events = []
        added_citations = defaultdict(list)        # 成功匹配的tail，返回补充citations，在后处理时添加
        statement_idx = 0
        
        inputs = self.tokenizer.build_chat_input(prompt, history=[], role="user")
        if "token_type_ids" in inputs:
            del inputs["token_type_ids"]
        # inputs = inputs.to(self.device)
        input_ids_tensor = inputs["input_ids"][0]
        input_ids_list = input_ids_tensor.tolist() 
        # print(input_ids)
        # print(type(input_ids))
        
        # 1. 初始化
        # input_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        self.generated_ids = input_ids_list[:]
        self.kv_cache = None
        
        # 方案：预热时只计算前 n-1 个 token 的 KV Cache
        # 这样在进入循环的第一步时，传入第 n 个 token，刚好衔接上，不会重复
        if len(input_ids_tensor) > 1:
            # 如果 prompt 长度大于 1，预热前 n-1 个
            _, self.kv_cache = self._generate_token_step(input_ids_tensor[:-1], None)
        else:
            # 如果 prompt 只有一个词，不需要预热，直接依靠循环第一步生成
            self.kv_cache = None
        
        # # 先预热 KV Cache
        # _, self.kv_cache = self._generate_token_step(input_ids_tensor, None)
        
        # 开始生成
        step = 0
        prompt_len = len(input_ids_list)
        
        inside_citation = False
        
        while len(self.generated_ids) < prompt_len + max_new_tokens:
            step += 1
            
            # A. 正常生成下一个 Token (作为 Base)
            last_token = self.generated_ids[-1]
            next_token_id, next_kv = self._generate_token_step([last_token], self.kv_cache)
            
            # ==========================================
            # 状态检查：引用保护
            # ==========================================
            # 解码最近的一小段窗口来检查是否进入或退出 citation
            # 窗口大小不需要很大，只要能覆盖 <cite> 标签即可
            check_window = self.generated_ids[-3:] + [next_token_id]
            recent_text = self.tokenizer.decode(check_window, skip_special_tokens=True)
            
            if not inside_citation:
                # 检查进入：兼容 <cite 和 <cite>
                if "<cite" in recent_text:
                    inside_citation = True
                    print(" [Lock] Enter Citation")
                    statement_idx += 1
                    copy_events.append({
                        'recent_text': recent_text,
                        'status': 'enter citation'
                    })
            else:
                # 检查退出：兼容 </cite 和 </cite>
                if "</cite" in recent_text:
                    inside_citation = False
                    print(" [Unlock] Exit Citation")
            
            if DEBUG:
                current_output = self.tokenizer.decode(self.generated_ids[prompt_len:], skip_special_tokens=True)
                
            # B. 检查是否触发替换逻辑
            # 我们只在特定步数检查，且只检查新生成的部分
            match_found = False
            
            if not inside_citation and step % check_every == 0:
                
                output_tokens = self.generated_ids[prompt_len:]
                current_tokens = output_tokens[-(self.tail_len-1):]
                current_tokens.append(next_token_id)
                
                current_text = self.tokenizer.decode(current_tokens, skip_special_tokens=True)
                # 加上刚刚生成的这个词，看看是否构成了前缀
                # full_text_snapshot = current_text + next_token_str
                full_text_snapshot = current_text
                
                # 1. 寻找最佳匹配的前缀
                # match, score = self._find_best_match_reranker(full_text_snapshot, threshold=0.7)
                match, score = self._find_best_match_hybrid(full_text_snapshot, threshold=0.7)
                
                if match:
                    prefix = match['prefix']
                    tail = match['tail']
                    sentence_id = match['sentence_id']
                    
                    copy_events.append({
                        'current_text': full_text_snapshot,
                        'prefix': prefix,
                        'tail': tail,
                        'sentence_id': sentence_id,
                        'score': score
                    })
                    
                    if language == 'en' and tail[0] != ' ':
                        tail = ' ' + tail
                    
                    # 2. 【核心逻辑】类型一致性校验 (多Token版)
                    # ------------------------------------------------------------------
                    lookahead_count = 4  
                    temp_gen_ids = []
                    
                    # 此时 next_token_id 已经生成但还没加入 generated_ids
                    # 我们先把它算作 lookahead 的第一个
                    current_lookahead_token = next_token_id
                    current_lookahead_kv = next_kv
                    
                    temp_gen_ids.append(current_lookahead_token)
                    
                    # 暂存用于预读的 KV Cache (以免污染主循环)
                    last_kv_snapshot = current_lookahead_kv 
                    
                    # 开始预读 (Lookahead)
                    for _ in range(lookahead_count - 1):
                        la_next_id, la_next_kv = self._generate_token_step(
                            [temp_gen_ids[-1]], 
                            last_kv_snapshot
                        )
                        temp_gen_ids.append(la_next_id)
                        last_kv_snapshot = la_next_kv
                        
                        if la_next_id == self.tokenizer.eos_token_id:
                            break
                    
                    # 解码
                    generated_lookahead_str = self.tokenizer.decode(temp_gen_ids, skip_special_tokens=True)
                        
                    
                    # 你的设定：target_lookahead_str 就是整个 tail
                    target_lookahead_str = tail 
                    
                    tail_ids = self.tokenizer.encode(target_lookahead_str, add_special_tokens=False)
                    
                    # --- 类型一致性检查 ---
                    if any(tag in generated_lookahead_str for tag in ('<cite', '<statement', '/statement')):
                        is_type_consistent = False
                    elif self.check_repeat(current_tokens, tail_ids):
                        is_type_consistent = False
                    else:
                        # is_type_consistent = SemanticCategoryChecker.check_semantic_consistency(generated_lookahead_str, target_lookahead_str)
                        
                        is_type_consistent = True
                        
                        # is_type_consistent = StanzaTokenTypeChecker.check_consistency(generated_lookahead_str, target_lookahead_str)
                    
                    copy_events.append({
                        'generated_lookahead_str': generated_lookahead_str,
                        'target (tail)': target_lookahead_str,
                        'is_type_consistent': is_type_consistent
                    })
                    
                    if is_type_consistent:
                        print(f"\n[触发替换检查] 模型预读: '{generated_lookahead_str}' | 目标: '{target_lookahead_str}' | 类型一致: YES")
                        
                        # 3. 【修改后逻辑】逐Token验证并引导 (Token-by-Token Verification)
                        # -----------------------------------------------------------
                        
                        
                        if len(tail_ids) > 0:
                            # 临时变量，用于记录成功引导了多少个 token
                            accepted_ids = []
                            # 临时指针，用于迭代 tail
                            current_kv = self.kv_cache
                            
                            # 阈值设置
                            top_k_check = 10   # 必须在 Top 20 里
                            prob_threshold = 0.01 # 概率必须大于 1% (根据模型置信度调整)
                            
                            # 我们需要当前生成的最后一个 token 来驱动 tail 的第一个 token 的预测
                            # 注意：主循环中的 self.generated_ids 包含了之前的历史
                            # 我们现在的输入应该是 self.generated_ids[-1] (即上一步生成的词)
                            # 但请注意，主循环里 next_token_id 还没加进去。
                            # 实际上，我们需要基于 self.generated_ids 的末尾来预测 tail[0]
                            # 所以输入就是 self.generated_ids[-1]
                            
                            last_input_id = self.generated_ids[-1]
                            
                            print(f"开始逐Token引导验证 (Tail长度: {len(tail_ids)})...")
                            
                            for i, target_id in enumerate(tail_ids):
                                # 单步推理：计算下一个 token 的概率分布
                                # 注意：这里只做推理，不更新 self.kv_cache，直到我们决定接受它
                                step_input = torch.tensor([[last_input_id]], device=self.model.device)
                                
                                # 构造对应长度的 mask (当前KV长度 + 1)
                                current_context_len = current_kv[0][0].shape[2]
                                attn_mask = torch.ones((1, current_context_len + 1), device=self.model.device)
                                
                                with torch.no_grad():
                                    outputs = self.model(
                                        input_ids=step_input,
                                        past_key_values=current_kv,
                                        attention_mask=attn_mask,
                                        use_cache=True
                                    )
                                
                                next_token_logits = outputs.logits[:, -1, :]
                                probs = torch.softmax(next_token_logits, dim=-1)
                                
                                # --- 核心检查逻辑 ---
                                # 1. 获取目标 token 的概率
                                target_prob = probs[0, target_id].item()
                                
                                # 2. 检查 Top-K
                                topk_probs, topk_indices = torch.topk(probs, k=top_k_check, dim=-1)
                                is_in_topk = (topk_indices == target_id).any().item()
                                
                                # 调试日志
                                # target_token_str = self.tokenizer.decode([target_id])
                                # print(f"  Step {i}: Target='{target_token_str}' | Prob={target_prob:.4f} | InTop{top_k_check}={is_in_topk}")
                                
                                if is_in_topk and target_prob >= prob_threshold:
                                    # [通过验证] -> 接受这个 token
                                    accepted_ids.append(target_id)
                                    
                                    # 更新状态用于下一步
                                    current_kv = outputs.past_key_values
                                    last_input_id = target_id
                                else:
                                    # [验证失败] -> 立即中断
                                    print(f"  [中断] Token '{self.tokenizer.decode([target_id])}' 验证失败 (Prob: {target_prob:.4f}, InTopK: {is_in_topk})")
                                    break
                            
                            # --- 结算 ---
                            if len(accepted_ids) > 0:
                                # 将成功验证的部分加入到真正的模型状态中
                                self.kv_cache = current_kv
                                self.generated_ids.extend(accepted_ids)
                                match_found = True # 告诉主循环我们已经处理了（至少处理了一部分）
                                accepted_text = self.tokenizer.decode(accepted_ids)
                                print(f"成功引导 {len(accepted_ids)}/{len(tail_ids)} 个Token: '{accepted_text}'")
                                
                                if len(accepted_ids) == len(tail_ids):
                                    # 完全匹配才算引用
                                    added_citations[statement_idx].extend(sentence_id)
                                
                                    copy_events.append({
                                        'accepted_text': accepted_text,
                                        'added_citations': (statement_idx, sentence_id)
                                    })
                                else:
                                    copy_events.append({
                                        'accepted_text': accepted_text,
                                        'added_citations': None
                                    }) 
                                
                            else:
                                print("引导完全失败，无 Token 被接受")
                                copy_events.append({
                                    'accepted_text': '',
                                    'added_citations': None
                                })
                                # match_found = False # 保持 False，主循环会使用原始生成的 next_token
                                
                        else:
                            print("[警告] Tail 为空，跳过替换")

                    else:
                        print(f"\n[跳过替换] 模型预读: '{generated_lookahead_str}' | 目标: '{target_lookahead_str}' | 类型不一致")
                        # 不做任何操作，主循环会继续把 next_token_id 加进去             
            # C. 如果没有发生替换，接受模型生成的 Token
            if not match_found:
                self.generated_ids.append(next_token_id)
                self.kv_cache = next_kv
                
            # 终止条件
            if next_token_id in self.terminators:
                break

        output = self.generated_ids[prompt_len:]
        return self.tokenizer.decode(output, skip_special_tokens=True), added_citations, copy_events

    # def __del__(self):
    #     if hasattr(self.reranker, 'stop_self_pool'):
    #         self.reranker.stop_self_pool()
            

# --------------------------
# Main QA logic
# --------------------------
def process_dataset_qa(
    samples: List[Dict[str, Any]],
    output_file: str,
    model_path: str,    # 注意这里改成 path，因为 replacer 需要初始化
    reranker_path: str, # 新增 reranker path
    prefix_tail_file: str = None,
    extra_prefix_tail_file: str = None,
    *,
    context_char_limit: int = 32000,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    overwrite = False
) -> List[Dict[str, Any]]:
    """主处理逻辑"""

    # 1. 初始化结果列表
    if os.path.exists(output_file):
        if overwrite:
            open(output_file, 'w').close()   
            results: List[Dict[str, Any]] = []
        else:
            with jsonlines.open(output_file, 'r') as f:
                results = [x for x in f]
    else:
        results: List[Dict[str, Any]] = []
        
    s = set(x['idx'] for x in results)
    need_list = [x for x in samples if x['idx'] not in s]
    # need_list = [x for x in samples if x['idx'] in [9, 737, 744]]
    
    if len(need_list) == 0:
        return results
    
    # 2. 构建 prefix-tail 索引
    prefix_tail_index = init_prefix_tail_index(prefix_tail_file, extra_prefix_tail_file, s)

    print(f"Initializing Replacer with model: {model_path} and reranker: {reranker_path}")    
    model, tokenizer = load_model(model_path)
    reranker = FlagReranker(reranker_path, use_fp16=True, device='cuda:1')
    # Warmup!
    _ = reranker.compute_score([["hello", "world"]], batch_size=1)
    print("✅ Reranker warmed up.")
    
    with open(output_file, "a", encoding="utf-8") as fout:
        for ex in tqdm(need_list, desc="Examples"):
            dataset = ex.get("dataset", "") or ""
            query = ex.get("query", "") or ""
            few_shot_scores = ex.get("few_shot_scores", "") or ""
            context = ex.get("context", "") or ""
            language = ex.get("language", "zh")
            idx_val = ex.get("idx", None)
            answer = ex.get("answer", "") or ""
            
            
            # if idx_val not in [208]: continue
            # if idx_val == 7: continue
            
            if DEBUG:
                with open(debug_file, "a") as f:
                    f.write(f"idx: {idx_val}\n")
                    f.write(f"query: {query}\n")
                    
            start_time = datetime.now()
                    
            replacer = SafeLongContextQAReplacer(model, tokenizer, reranker, language=language)
            
            # --- Prompt 构建 ---
            prompt_full, sents, splited_context = build_full_prompt(context, query, language)
            
            # 文本截断：注意这里使用 replacer.tokenizer
            prompt, prompt_len = truncate_from_middle(prompt_full, context_char_limit, replacer.tokenizer)

            # --- 获取当前样本的 Prefix-Tail Pairs ---
            current_prefix_tail_pairs = []
            if idx_val in prefix_tail_index:
                current_prefix_tail_pairs = prefix_tail_index[idx_val]
            else:
                # 如果没有 pair，按你的原逻辑是退出，或者你可以选择继续生成但不做替换
                print(f"!No prefix-tail pairs for question id: {idx_val}")
                print(f"Question: {query}")
                exit() 
                # continue 

            # --- 生成 ---
            replacer.set_knowledge_pairs(current_prefix_tail_pairs)
            
            try:
                # 直接传入格式化后的 prompt 字符串
                prediction, added_citations, copy_events = replacer.generate(
                    prompt=prompt, 
                    max_new_tokens=max_tokens,
                    check_every=1, # 可以根据需要调整检查频率
                    language=language
                )
            
            except torch.cuda.OutOfMemoryError:
                print(f"!!!!OOM on idx {idx_val}, skipping or requires restart.")
                torch.cuda.empty_cache()
                # prediction = f"OOM on idx {idx_val}"
                prediction = ""
                added_citations = None
                copy_events = [{"error": "OOM"}]
            except Exception as e:
                print(f"!!!!Error on idx {idx_val}")
                traceback.print_exc()
                prediction = ""
                added_citations = None
                copy_events = [{"error": str(e)}]
            
            prediction = prediction.strip()
            if not prediction.endswith('</statement>'):
                prediction += '<cite></cite></statement>'
                
            # --- 后处理 ---
            result = postprocess(prediction, sents, splited_context, added_citations)
            
            if result['answer'] == "":
                result['answer'] = prediction
                copy_events.append({"status": "Prediction None."})
            
            end_time = datetime.now()
            time_delta = end_time - start_time

            obj = {
                "idx": idx_val,
                "dataset": dataset,
                "language": language,
                "query": query,
                "answer": answer,
                "few_shot_scores": few_shot_scores,
                "prediction": result['answer'],
                "raw_prediction": prediction,
                "context_truncated": (context_char_limit is not None and len(prompt_full) > len(prompt)),
                "prefix_tail_pairs_used": len(current_prefix_tail_pairs),
                "statements": result['statements_with_citations'],
                "copy_events": copy_events,
                "prompt_len (token)": prompt_len,
                "execution_time": time_delta.total_seconds()
            }
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            fout.flush()
            results.append(obj)
            
    # if hasattr(reranker, 'stop_self_pool'):
    #     reranker.stop_self_pool()
            
    return results


# --------------------------
# CLI
# --------------------------
def main():
    global DEBUG, debug_file
    
    parser = argparse.ArgumentParser(
        description="QA over long context with prefix-tail matching (Safe Replacer)."
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Input JSON file. A list of items with {query, context, language, idx, ...}")
    parser.add_argument("--output", type=str, required=True,
                        help="Output JSONL file with per-item answers.")
    parser.add_argument("--model", type=str, default="Meta-Llama-3.1-8B-Instruct",
                        help="Model path or name.")
    parser.add_argument("--reranker", type=str, default="/data/zhanyirui/LLM/bge-reranker-v2-m3",
                        help="Reranker model path.")
    parser.add_argument("--prefix-tail-file", type=str, default=None,
                        help="JSONL file containing prefix-tail pairs.")
    parser.add_argument("--extra-prefix-tail-file", type=str, default=None,
                        help="Another JSONL file with extra prefix-tail pairs.")
    # API key related args removed as we are using local model class
    parser.add_argument("--max-tokens", type=int, default=1024,
                        help="max_tokens for generation per item.")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="sampling temperature (not used in greedy search, but kept for interface).")
    parser.add_argument("--context-char-limit", type=int, default=None,
                        help="Optional: truncate context (in chars) before sending to LLM.")
    parser.add_argument('--overwrite', action='store_true', help="Overwrite results")
    parser.add_argument('--debug', action='store_true', help="Enable debug output")
    parser.add_argument('--debug-file', default="./debug.txt")
    args = parser.parse_args()
    
    DEBUG = args.debug
    debug_file = args.debug_file

    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found")
        return

    data_samples = load_input_json(args.input)

    start_time = datetime.now()

    # 调用处理函数
    results = process_dataset_qa(
        samples=data_samples,
        output_file=args.output,
        model_path=args.model,        # 传入模型路径
        reranker_path=args.reranker,  # 传入 reranker 路径
        prefix_tail_file=args.prefix_tail_file,
        extra_prefix_tail_file=args.extra_prefix_tail_file,
        context_char_limit=args.context_char_limit,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        overwrite=args.overwrite
    )
    
    end_time = datetime.now()
    time_delta = end_time - start_time
    print(f"运行耗时: {time_delta}")

    base_name = os.path.basename(args.output)
    file_name_without_ext = os.path.splitext(base_name)[0]
    
    # 确保输出目录存在
    os.makedirs("./longbench_output", exist_ok=True)
    longbench_file_path = f"./longbench_output/{file_name_without_ext}.json"
    
    results = sorted(results, key=lambda x: x["idx"])
    results.append({'Total time': time_delta.total_seconds(), 'dataset': 'None'})
    with open(longbench_file_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print("Result file saved in:", longbench_file_path)
    
    print("=== Stats ===")
    print(f"Total examples: {len(data_samples)}")
    print(f"Total answered: {len(results)}")
    if len(data_samples) > 0:
        empty = sum(1 for r in results if not r.get("answer"))
        print(f"Empty answers: {empty}")
    print("Done.")

if __name__ == "__main__":
    main()