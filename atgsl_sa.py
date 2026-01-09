# atgsl_sa.py
# 2 进程（共享 1 张 GPU: cuda:0）做 token 级搜索（预训练 BERT MLM 生成候选），
# 每个样本 10 次独立攻击；每次随机选 3~10 个 token 同时扰动；
# 取 delta_p 最大的对抗样本保存（不要求翻转）；若 10 次都不下降则丢弃。
#
# 并行策略：把数据切成 4 个 shard（1/4 颗粒度），2 个进程按 shard 分配：
#   rank0 -> shard0 + shard2
#   rank1 -> shard1 + shard3
# 覆盖全量样本，同时满足“按 1/4 切分”的诉求。
#
# 输出：jsonl（每行一个保留样本），最后汇总 kept / flipped / dropped / avg_delta 等统计。
import os
import json
import math
import random
import re
import multiprocessing as mp
from typing import List, Dict, Any, Tuple, Optional

import torch
import torch.nn.functional as F
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    BertForMaskedLM,
)
from peft import PeftModel
from tqdm import tqdm


# ================= 配置 =================
MODEL_NAME = "hfl/chinese-bert-wwm-ext"
TEST_PATH = os.path.join("dataset", "test_data.jsonl")
LORA_CHECKPOINT = "./bert1_lora_fraud/checkpoint-5115"

OUTPUT_JSONL = os.path.join("dataset", "atgsl_sa_attack_results.jsonl")
TMP_DIR = os.path.join("dataset", "_tmp_sa_mlm")

MAX_LEN = 256

TOPK = 10

NUM_PROCESSES = 2     # 2 个进程
NUM_SHARDS = 4        # 先切成 4 份（1/4 粒度）
CUDA_DEVICE = "cuda:0"  # 2 进程共享同一张卡

# 攻击策略
NUM_RESTARTS = 10          # 每个样本 10 次独立攻击
K_MIN, K_MAX = 3, 10       # 每次同时扰动 token 数 3~10
MAX_POS_TRIES = 50         # 为了凑够可替换位置的尝试上限（避免死循环）

SEED = 42

TEXT_COL = "specific_dialogue_content"
LABEL_COL = "is_fraud"
# =======================================


def clean_chinese_spacing(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r'(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])', '', text)
    text = re.sub(r'\s+([，。！？、：；])', r'\1', text)
    text = re.sub(r'([，。！？、：；])\s+', r'\1', text)
    return text.strip()


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def shard_indices(n: int, num_shards: int) -> List[List[int]]:
    shards = [[] for _ in range(num_shards)]
    for i in range(n):
        shards[i % num_shards].append(i)
    return shards


# =================== 模型封装 ===================
class VictimBERT1:
    def __init__(self, device: torch.device, tokenizer: BertTokenizerFast):
        base_model = BertForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=2
        )
        self.model = PeftModel.from_pretrained(base_model, LORA_CHECKPOINT).to(device)
        self.model.eval()
        self.device = device
        self.tokenizer = tokenizer

    @torch.no_grad()
    def prob_true(self, text: str, true_label: int) -> float:
        enc = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        ).to(self.device)
        probs = F.softmax(self.model(**enc).logits, dim=-1)
        return float(probs[0, true_label].item())

    @torch.no_grad()
    def pred(self, text: str) -> int:
        enc = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        ).to(self.device)
        return int(torch.argmax(self.model(**enc).logits, dim=-1).item())


class GeneratorMLM:
    def __init__(self, device: torch.device, tokenizer: BertTokenizerFast):
        self.model = BertForMaskedLM.from_pretrained(MODEL_NAME).to(device)
        self.model.eval()
        self.device = device
        self.tokenizer = tokenizer
        self.mask_id = tokenizer.mask_token_id

    @torch.no_grad()
    def candidates(self, tokens: List[str], idx: int, topk: int = TOPK) -> List[str]:
        masked = tokens.copy()
        masked[idx] = self.tokenizer.mask_token
        masked_text = self.tokenizer.convert_tokens_to_string(masked)

        enc = self.tokenizer(
            masked_text,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        ).to(self.device)

        logits = self.model(**enc).logits
        mask_pos = (enc["input_ids"][0] == self.mask_id).nonzero(as_tuple=True)[0]
        if len(mask_pos) == 0:
            return []

        probs = F.softmax(logits[0, mask_pos[0]], dim=-1)
        top_ids = probs.topk(topk).indices.tolist()
        return self.tokenizer.convert_ids_to_tokens(top_ids)


def is_bad_token(tok: str) -> bool:
    # 过滤明显不适合替换的 token
    if tok is None or tok == "":
        return True
    if tok.startswith("##"):  # 中文 BERT 虽不常见，但保守过滤
        return True
    if tok in ["[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"]:
        return True
    return False


# =================== 攻击策略 ===================
def one_restart_attack(
    rng: random.Random,
    tokenizer: BertTokenizerFast,
    victim: VictimBERT1,
    gen: GeneratorMLM,
    orig_tokens: List[str],
    orig_prob: float,
    true_label: int,
) -> Optional[Tuple[str, float, List[Dict[str, Any]]]]:
    """
    一次独立攻击：
    - 随机选 k 个位置（k∈[3,10]），对每个位置用 MLM 给候选，随机取一个候选替换
    - 最终得到一个同时替换了 k 个位置的对抗文本
    返回：(adv_text, delta_p, replacements) 或 None（本次没形成有效替换）
    """
    L = len(orig_tokens)
    if L <= 0:
        return None

    attackable_len = min(L, MAX_LEN - 2)

    k = rng.randint(K_MIN, K_MAX)
    k = min(k, attackable_len)

    # 采样位置：尽量避开不可替换 token（比如纯标点、特殊 token）
    chosen = set()
    tries = 0
    while len(chosen) < k and tries < MAX_POS_TRIES:
        tries += 1
        idx = rng.randint(0, attackable_len - 1)
        if is_bad_token(orig_tokens[idx]):
            continue
        chosen.add(idx)

    if len(chosen) < 1:
        return None

    new_tokens = orig_tokens.copy()
    replacements: List[Dict[str, Any]] = []

    # 同时扰动：对每个位置单独 mask -> 抽一个候选 -> 写回 new_tokens
    for pos in sorted(chosen):
        cands = gen.candidates(new_tokens, pos, topk=TOPK)
        if not cands:
            continue

        # 过滤掉原词、坏 token
        orig_tok = new_tokens[pos]
        cands = [c for c in cands if (c != orig_tok and not is_bad_token(c))]
        if not cands:
            continue

        picked = rng.choice(cands)
        new_tokens[pos] = picked
        replacements.append({"pos": int(pos), "orig": orig_tok, "new": picked})

    # 如果一个都没换成，就算失败
    if not replacements:
        return None

    adv_text = tokenizer.convert_tokens_to_string(new_tokens)
    adv_text = clean_chinese_spacing(adv_text)

    p_new = victim.prob_true(adv_text, true_label)
    delta_p = orig_prob - p_new
    return adv_text, float(delta_p), replacements


def attack_sample(
    rng: random.Random,
    tokenizer: BertTokenizerFast,
    victim: VictimBERT1,
    gen: GeneratorMLM,
    text: str,
    label: int,
) -> Optional[Dict[str, Any]]:
    """
    对单个样本做 10 次独立攻击，取 delta_p 最大者保存：
    - 若 best_delta_p > 0：保留（不要求翻转）
    - 否则：丢弃（返回 None）
    """
    orig_text = clean_chinese_spacing(text)

    orig_tokens = tokenizer.tokenize(orig_text)
    orig_tokens = orig_tokens[: MAX_LEN - 2]
    if not orig_tokens:
        return None

    # 注意：原脚本的 x_adv=text 可能包含换行/空格导致 tokenization 不一致，这里统一用 orig_text
    orig_prob = victim.prob_true(orig_text, label)
    pred_orig = victim.pred(orig_text)

    best_adv = None
    best_delta = 0.0
    best_rep: List[Dict[str, Any]] = []

    for _ in range(NUM_RESTARTS):
        out = one_restart_attack(
            rng=rng,
            tokenizer=tokenizer,
            victim=victim,
            gen=gen,
            orig_tokens=orig_tokens,
            orig_prob=orig_prob,
            true_label=label,
        )
        if out is None:
            continue
        adv_text, delta_p, reps = out
        if delta_p > best_delta:
            best_delta = delta_p
            best_adv = adv_text
            best_rep = reps

    if best_adv is None or best_delta <= 0.0:
        return None

    pred_adv = victim.pred(best_adv)
    success = (pred_adv != label)

    return {
        "original_text": orig_text,
        "adversarial_text": best_adv,
        "label": int(label),
        "delta_p": float(best_delta),
        "success": bool(success),
        "pred_orig": int(pred_orig),
        "pred_adv": int(pred_adv),
        "replacements": best_rep,
    }


# =================== 多进程 Worker ===================
def worker(rank: int, indices: List[int], data: List[Dict[str, Any]], out_path: str, stat_queue: mp.Queue):
    # 每个进程固定随机种子（不同 rank）
    rng = random.Random(SEED + 1000 * rank)
    torch.manual_seed(SEED + 1000 * rank)

    # CPU 线程数限制一下，避免 2 进程互相抢
    try:
        torch.set_num_threads(1)
    except Exception:
        pass

    device = torch.device(CUDA_DEVICE if torch.cuda.is_available() else "cpu")

    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
    victim = VictimBERT1(device=device, tokenizer=tokenizer)
    gen = GeneratorMLM(device=device, tokenizer=tokenizer)

    kept = 0
    flipped = 0
    dropped = 0
    sum_delta = 0.0

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fout:
        for i in tqdm(indices, desc=f"Worker-{rank}", position=rank):
            sample = data[i]
            text = sample[TEXT_COL]
            label = int(sample[LABEL_COL])

            res = attack_sample(rng, tokenizer, victim, gen, text, label)
            if res is None:
                dropped += 1
                continue

            kept += 1
            sum_delta += float(res["delta_p"])
            if res["success"]:
                flipped += 1

            fout.write(json.dumps(res, ensure_ascii=False) + "\n")

    stat_queue.put({
        "rank": rank,
        "kept": kept,
        "flipped": flipped,
        "dropped": dropped,
        "sum_delta": sum_delta,
        "out_path": out_path,
    })


def merge_jsonl(paths: List[str], merged_path: str):
    os.makedirs(os.path.dirname(merged_path), exist_ok=True)
    with open(merged_path, "w", encoding="utf-8") as out:
        for p in paths:
            if not os.path.exists(p):
                continue
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        out.write(line)


def main():
    data = load_jsonl(TEST_PATH)
    n = len(data)
    if n == 0:
        raise RuntimeError(f"Empty dataset: {TEST_PATH}")

    # 先切成 4 shard（1/4 粒度），再分给 2 个 worker
    shards = shard_indices(n, NUM_SHARDS)
    # rank0: shard0 + shard2, rank1: shard1 + shard3
    rank_to_indices = [
        shards[0] + shards[2],
        shards[1] + shards[3],
    ]

    os.makedirs(TMP_DIR, exist_ok=True)
    tmp_paths = [os.path.join(TMP_DIR, f"part_{r}.jsonl") for r in range(NUM_PROCESSES)]

    stat_queue: mp.Queue = mp.Queue()
    procs = []
    for r in range(NUM_PROCESSES):
        p = mp.Process(
            target=worker,
            args=(r, rank_to_indices[r], data, tmp_paths[r], stat_queue),
        )
        p.start()
        procs.append(p)

    stats = []
    for _ in range(NUM_PROCESSES):
        stats.append(stat_queue.get())

    for p in procs:
        p.join()

    # merge
    merge_jsonl(tmp_paths, OUTPUT_JSONL)

    total_kept = sum(s["kept"] for s in stats)
    total_flipped = sum(s["flipped"] for s in stats)
    total_dropped = sum(s["dropped"] for s in stats)
    total_sum_delta = sum(s["sum_delta"] for s in stats)

    print("\n===== ATGSL-SA (BERT-MLM token search, 2proc/1GPU) Summary =====")
    print(f"Total samples : {n}")
    print(f"Kept          : {total_kept}")
    print(f"Flipped       : {total_flipped}")
    print(f"Dropped       : {total_dropped}")
    if total_kept > 0:
        print(f"Avg delta_p   : {total_sum_delta / total_kept:.6f}")
    print(f"Output        : {OUTPUT_JSONL}")
    print(f"Temp parts    : {tmp_paths}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
