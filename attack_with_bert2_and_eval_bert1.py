import json
import os
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    BertForMaskedLM,
)
from peft import PeftModel


# ================= 配置 =================
MODEL_NAME = "hfl/chinese-bert-wwm-ext"

TEST_PATH = os.path.join("dataset", "test_data.jsonl")

BERT1_LORA = "./bert1_lora_fraud/checkpoint-5115"
BERT2_LORA = "./bert2_lora_mlm"

MAX_LEN = 256
TOPK = 5           # BERT2 给的候选数
MAX_ATTACK_POS = 20  # 最多尝试多少个位置

TEXT_COL = "specific_dialogue_content"
LABEL_COL = "is_fraud"
# =======================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)

# ---------- Load BERT1 (victim classifier) ----------
base_cls = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)
bert1 = PeftModel.from_pretrained(base_cls, BERT1_LORA).to(device)
bert1.eval()

# ---------- Load BERT2 (attack generator) ----------
base_mlm = BertForMaskedLM.from_pretrained(MODEL_NAME)
bert2 = PeftModel.from_pretrained(base_mlm, BERT2_LORA).to(device)
bert2.eval()


# ============== Dataset =================
class TestJsonlDataset(Dataset):
    def __init__(self, path):
        self.data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# ============== BERT1 prediction ==========
@torch.no_grad()
def predict_label(text):
    enc = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    ).to(device)
    logits = bert1(**enc).logits
    return torch.argmax(logits, dim=-1).item()


# ============== BERT2 one-shot attack =====
@torch.no_grad()
def bert2_attack(text, true_label):
    tokens = tokenizer.tokenize(text)
    tokens = tokens[: MAX_LEN - 2]

    orig_enc = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=MAX_LEN
    ).to(device)

    orig_logits = bert1(**orig_enc).logits
    orig_prob = F.softmax(orig_logits, dim=-1)[0, true_label].item()

    best_drop = 0.0
    best_tokens = None

    for i in range(min(len(tokens), MAX_ATTACK_POS)):
        masked_tokens = tokens.copy()
        masked_tokens[i] = tokenizer.mask_token
        masked_text = tokenizer.convert_tokens_to_string(masked_tokens)

        enc = tokenizer(
            masked_text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LEN
        ).to(device)

        logits = bert2(**enc).logits
        mask_pos = (enc["input_ids"][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
        if len(mask_pos) == 0:
            continue

        probs = F.softmax(logits[0, mask_pos[0]], dim=-1)
        top_ids = probs.topk(TOPK).indices.tolist()

        orig_token = tokens[i]

        for tid in top_ids:
            new_token = tokenizer.convert_ids_to_tokens(tid)

            if new_token == orig_token:
                continue
            if new_token.startswith("##"):
                continue

            new_tokens = tokens.copy()
            new_tokens[i] = new_token
            adv_text = tokenizer.convert_tokens_to_string(new_tokens)

            adv_enc = tokenizer(
                adv_text, return_tensors="pt",
                truncation=True, max_length=MAX_LEN
            ).to(device)

            adv_logits = bert1(**adv_enc).logits
            adv_prob = F.softmax(adv_logits, dim=-1)[0, true_label].item()

            drop = orig_prob - adv_prob
            if drop > best_drop:
                best_drop = drop
                best_tokens = new_tokens

    # 🔥 所有位置和候选都试完之后，才 return
    if best_tokens is None:
        return text

    return tokenizer.convert_tokens_to_string(best_tokens)


# ============== Evaluation =================
def main():
    dataset = TestJsonlDataset(TEST_PATH)

    correct_orig = 0
    correct_adv = 0

    for sample in tqdm(dataset, desc="Evaluating BERT2 attack"):
        text = sample[TEXT_COL]
        label = sample[LABEL_COL]

        # 原始预测
        pred_orig = predict_label(text)
        if pred_orig == label:
            correct_orig += 1

        # 对抗文本
        adv_text = bert2_attack(text, label)

        pred_adv = predict_label(adv_text)
        if pred_adv == label:
            correct_adv += 1

    n = len(dataset)
    print("\n===== Evaluation Result =====")
    print(f"Original accuracy: {correct_orig / n:.4f}")
    print(f"After BERT2 attack accuracy: {correct_adv / n:.4f}")
    print(f"Accuracy drop: {(correct_orig - correct_adv) / n:.4f}")


if __name__ == "__main__":
    main()
