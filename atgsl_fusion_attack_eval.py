import json
import os
import math
import random
import re
from tqdm import tqdm

import torch
import torch.nn.functional as F
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    BertForMaskedLM,
)
from peft import PeftModel


# ================= 配置 =================
MODEL_NAME = "hfl/chinese-bert-wwm-ext"

TEST_PATH = os.path.join("dataset", "test_data.jsonl")

BERT1_LORA = "./bert1_lora_fraud/checkpoint-5115"  # 你的分类器 LoRA
BERT2_LORA = "./bert2_lora_mlm"                    # 你的生成器 LoRA(MLM)

MAX_LEN = 256

# --- FUSION(SA) 超参 ---
MAX_STEPS = 30          # 每个样本 SA 迭代步数
T_INIT = 1.0            # 初始温度
ALPHA = 0.9             # 降温系数
TOPK = 10               # 每次 mask 时 BERT2 给多少候选
MAX_ATTACK_POS = 80     # 每步最多考虑多少位置（提速；可调大）

# --- 输出（可选）---
SAVE_ADV = False
OUTPUT_JSON = os.path.join("dataset", "atgsl_fusion_results.json")

TEXT_COL = "specific_dialogue_content"
LABEL_COL = "is_fraud"
# =======================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)

# ---------- Load BERT1 (victim classifier) ----------
base_cls = BertForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2
)
bert1 = PeftModel.from_pretrained(base_cls, BERT1_LORA).to(device)
bert1.eval()

# ---------- Load BERT2 (generator MLM) ----------
base_mlm = BertForMaskedLM.from_pretrained(MODEL_NAME)
bert2 = PeftModel.from_pretrained(base_mlm, BERT2_LORA).to(device)
bert2.eval()


def clean_chinese_spacing(text: str) -> str:
    # 去掉中文字符之间的空格
    text = re.sub(r'(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])', '', text)
    # 标点空格
    text = re.sub(r'\s+([，。！？、：；])', r'\1', text)
    text = re.sub(r'([，。！？、：；])\s+', r'\1', text)
    return text.strip()


@torch.no_grad()
def bert1_probs(text: str):
    enc = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    ).to(device)
    logits = bert1(**enc).logits
    return F.softmax(logits, dim=-1)[0]  # shape [2]


@torch.no_grad()
def bert1_pred(text: str) -> int:
    probs = bert1_probs(text)
    return int(torch.argmax(probs).item())


@torch.no_grad()
def bert2_topk_tokens(tokens, idx, topk=TOPK):
    """
    FUSION：候选由 BERT2 生成，而不是原始 MLM/词表
    输入 tokens（BERT tokenizer 的 token list）
    返回候选 token 字符串列表（已过滤一些无用项）
    """
    masked = tokens.copy()
    masked[idx] = tokenizer.mask_token
    masked_text = tokenizer.convert_tokens_to_string(masked)

    enc = tokenizer(
        masked_text,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    ).to(device)

    logits = bert2(**enc).logits

    mask_pos = (enc["input_ids"][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
    if len(mask_pos) == 0:
        return []

    probs = F.softmax(logits[0, mask_pos[0]], dim=-1)
    top_ids = probs.topk(topk).indices.tolist()
    cands = tokenizer.convert_ids_to_tokens(top_ids)

    orig_tok = tokens[idx]
    filtered = []
    for t in cands:
        if t == orig_tok:
            continue
        if t.startswith("##"):
            continue
        # 可选：过滤特殊符号（一般不会出现）
        if t in tokenizer.all_special_tokens:
            continue
        filtered.append(t)

    # 去重保持顺序
    seen = set()
    out = []
    for t in filtered:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def fusion_sa_attack(text: str, true_label: int):
    """
    ATGSL-FUSION：SA 框架不变，只是候选由 BERT2 来给。
    目标：让 bert1 的预测翻转（pred != true_label）
    """
    tokens = tokenizer.tokenize(text)[: MAX_LEN - 2]
    if len(tokens) == 0:
        return False, text

    x_adv = text
    probs = bert1_probs(x_adv)
    p_adv = float(probs[true_label].item())

    T = T_INIT

    for _ in range(MAX_STEPS):
        # --- 选位置：随机，但限制前 MAX_ATTACK_POS（提速）---
        L = min(len(tokens), MAX_ATTACK_POS)
        if L <= 0:
            break
        idx = random.randint(0, L - 1)

        cands = bert2_topk_tokens(tokens, idx, topk=TOPK)
        if not cands:
            T *= ALPHA
            continue

        # --- 选候选：可以随机，也可以小范围尝试选最优 ---
        # 这里用 “小范围择优”：在候选里挑让 p(true) 最小的那个（黑盒评分）
        best_local = None
        best_p = None

        for w_new in cands:
            new_tokens = tokens.copy()
            new_tokens[idx] = w_new
            x_new = tokenizer.convert_tokens_to_string(new_tokens)

            probs_new = bert1_probs(x_new)
            p_new = float(probs_new[true_label].item())

            if best_p is None or p_new < best_p:
                best_p = p_new
                best_local = (new_tokens, x_new, p_new)

        if best_local is None:
            T *= ALPHA
            continue

        new_tokens, x_new, p_new = best_local
        delta = p_new - p_adv  # <0 表示更“攻击性”（降低真标签概率）

        # --- SA 接受准则 ---
        if (delta < 0) or (random.random() < math.exp(-delta / max(T, 1e-8))):
            tokens = new_tokens
            x_adv = x_new
            p_adv = p_new

        # --- 成功判定：预测翻转 ---
        pred = bert1_pred(x_adv)
        if pred != true_label:
            return True, clean_chinese_spacing(x_adv)

        T *= ALPHA

    return False, clean_chinese_spacing(x_adv)


def main():
    # 读测试集
    data = []
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))

    correct_orig = 0
    correct_adv = 0

    saved = []

    for sample in tqdm(data, desc="ATGSL-FUSION attacking"):
        text = sample[TEXT_COL]
        y = int(sample[LABEL_COL])

        # 原始
        pred0 = bert1_pred(text)
        if pred0 == y:
            correct_orig += 1

        # 攻击
        success, adv_text = fusion_sa_attack(text, y)

        pred1 = bert1_pred(adv_text)
        if pred1 == y:
            correct_adv += 1

        if SAVE_ADV:
            saved.append({
                "original_text": text,
                "adversarial_text": adv_text,
                "label": y,
                "success": bool(success),
                "pred_orig": int(pred0),
                "pred_adv": int(pred1),
            })

    n = len(data)
    print("\n===== ATGSL-FUSION Evaluation =====")
    print(f"Samples: {n}")
    print(f"Original accuracy: {correct_orig / n:.4f}")
    print(f"After FUSION attack accuracy: {correct_adv / n:.4f}")
    print(f"Accuracy drop: {(correct_orig - correct_adv) / n:.4f}")

    if SAVE_ADV:
        with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
            json.dump(saved, f, ensure_ascii=False, indent=2)
        print(f"Saved adversarial results to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
