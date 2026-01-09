import json
import os
import math
import random
from tqdm import tqdm

import torch
import torch.nn.functional as F
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    BertForMaskedLM,
)
from peft import PeftModel

# ================== 配置 ==================
MODEL_NAME = "hfl/chinese-bert-wwm-ext"

TRAIN_PATH = os.path.join("dataset", "train_data.jsonl")
LORA_CHECKPOINT = "./bert1_lora_fraud/checkpoint-5115"

OUTPUT_JSONL = os.path.join(
    "dataset", "bert2_train_mlm.jsonl"
)

MAX_LEN = 256
MAX_STEPS = 30
T_INIT = 1.0
ALPHA = 0.9
TOPK = 10

DELTA_P_THRESHOLD = 0.0  # 可以很低，因为我们做了 best-per-mask

TEXT_COL = "specific_dialogue_content"
LABEL_COL = "is_fraud"
# =========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)

# -------- Victim model (BERT1) --------
base_model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)
bert1 = PeftModel.from_pretrained(
    base_model,
    LORA_CHECKPOINT
).to(device)
bert1.eval()

# -------- MLM for candidate generation --------
mlm_model = BertForMaskedLM.from_pretrained(
    MODEL_NAME
).to(device)
mlm_model.eval()


@torch.no_grad()
def fraud_prob(text, true_label):
    enc = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    ).to(device)
    logits = bert1(**enc).logits
    probs = F.softmax(logits, dim=-1)
    return probs[0, true_label].item()


@torch.no_grad()
def mlm_candidates(tokens, idx):
    masked = tokens.copy()
    masked[idx] = tokenizer.mask_token
    masked_text = tokenizer.convert_tokens_to_string(masked)

    enc = tokenizer(
        masked_text,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    ).to(device)

    logits = mlm_model(**enc).logits
    mask_pos = (
        enc["input_ids"][0] == tokenizer.mask_token_id
    ).nonzero(as_tuple=True)[0]

    if len(mask_pos) == 0:
        return []

    probs = F.softmax(logits[0, mask_pos[0]], dim=-1)
    top_ids = probs.topk(TOPK).indices
    return tokenizer.convert_ids_to_tokens(top_ids)


def atgsl_sa_collect_best_per_mask(text, true_label):
    """
    对一个样本跑 SA，
    对每个 mask 位置，只保留 Δp 最大的 token 替换
    """
    tokens = tokenizer.tokenize(text)[: MAX_LEN - 2]
    p_orig = fraud_prob(text, true_label)

    # key: mask_idx, value: (best_delta_p, best_token)
    best_per_pos = {}

    T = T_INIT
    cur_tokens = tokens.copy()
    cur_p = p_orig

    for _ in range(MAX_STEPS):
        if not cur_tokens:
            break

        idx = random.randint(0, len(cur_tokens) - 1)
        cands = mlm_candidates(cur_tokens, idx)
        if not cands:
            continue

        w_new = random.choice(cands)
        new_tokens = cur_tokens.copy()
        new_tokens[idx] = w_new
        new_text = tokenizer.convert_tokens_to_string(new_tokens)

        p_new = fraud_prob(new_text, true_label)
        delta_p = p_orig - p_new

        # === 核心：按 mask 位置取 best ===
        if delta_p > DELTA_P_THRESHOLD:
            if (
                idx not in best_per_pos
                or delta_p > best_per_pos[idx][0]
            ):
                best_per_pos[idx] = (delta_p, w_new)

        # SA 接受准则（仍保留）
        if (p_new < cur_p) or random.random() < math.exp((cur_p - p_new) / T):
            cur_tokens = new_tokens
            cur_p = p_new

        T *= ALPHA

    # 返回 [(mask_idx, token)]
    return [(idx, tok) for idx, (_, tok) in best_per_pos.items()]


def build_mlm_sample_from_pos(orig_tokens, mask_idx, target_token):
    masked = orig_tokens.copy()
    masked[mask_idx] = tokenizer.mask_token

    masked_text = tokenizer.convert_tokens_to_string(masked)
    target_id = tokenizer.convert_tokens_to_ids(target_token)

    if target_id == tokenizer.unk_token_id:
        return None

    return {
        "text": masked_text,
        "label": target_id
    }


def main():
    with open(TRAIN_PATH, "r", encoding="utf-8") as f:
        train_data = [json.loads(l) for l in f]

    total = 0
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as out:
        for sample in tqdm(train_data, desc="Building BM training data"):
            text = sample[TEXT_COL]
            label = sample[LABEL_COL]

            orig_tokens = tokenizer.tokenize(text)

            best_subs = atgsl_sa_collect_best_per_mask(text, label)

            for mask_idx, target_token in best_subs:
                if mask_idx >= len(orig_tokens):
                    continue

                s = build_mlm_sample_from_pos(
                    orig_tokens, mask_idx, target_token
                )
                if s is None:
                    continue

                out.write(
                    json.dumps(s, ensure_ascii=False) + "\n"
                )
                total += 1

    print(f"✅ 完成：生成 {total} 条 BERT2 MLM 训练样本")
    print(f"📄 输出文件：{OUTPUT_JSONL}")


if __name__ == "__main__":
    main()
