# train_bert2_lora_mlm.py
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset, random_split

from transformers import (
    BertTokenizerFast,
    BertForMaskedLM,
    TrainingArguments,
    Trainer,
    set_seed,
)

from peft import LoraConfig, get_peft_model


# ===================== 配置 =====================
MODEL_NAME = "hfl/chinese-bert-wwm-ext"

# 你生成的 BM 训练数据（jsonl，每行：{"text": "... [MASK] ...", "label": 720}）
TRAIN_JSONL = os.path.join("dataset", "bert2_train_mlm.jsonl")

OUTPUT_DIR = "./bert2_lora_mlm"

MAX_LEN = 256
SEED = 42

# 训练超参（按你资源可以改）
VAL_RATIO = 0.02                 # 留一点做验证（可设 0.0 不验证）
NUM_EPOCHS = 2
BATCH_SIZE = 16                  # 5090 可以更大；4060Ti 可先 8/16
GRAD_ACCUM = 1
LR = 2e-4                        # LoRA 常用学习率比全参大
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.0
LOG_STEPS = 50
SAVE_STEPS = 500
EVAL_STEPS = 500
FP16 = True                      # NVIDIA 显卡基本都可开
# ===============================================


class Bert2JsonlDataset(Dataset):
    """
    每行样本：
      - text: 含 [MASK] 的输入文本
      - label: 目标 token_id（int）
    """
    def __init__(self, path: str):
        self.data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                # 基本校验
                if "text" not in obj or "label" not in obj:
                    continue
                self.data.append(obj)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx]


@dataclass
class MLMOneMaskCollator:
    """
    将 {"text": "...[MASK]...", "label": token_id} -> 模型输入：
      input_ids, attention_mask, labels
    labels：除 [MASK] 位置为目标 token_id，其它位置为 -100
    """
    tokenizer: BertTokenizerFast
    max_length: int = 256

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        texts = [f["text"] for f in features]
        target_ids = [int(f["label"]) for f in features]

        enc = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]

        # 初始化 labels 为 -100
        labels = torch.full_like(input_ids, fill_value=-100)

        mask_id = self.tokenizer.mask_token_id

        for i in range(input_ids.size(0)):
            mask_pos = (input_ids[i] == mask_id).nonzero(as_tuple=True)[0]

            # 你的数据理论上每条正好 1 个 [MASK]；这里做防御
            if len(mask_pos) == 0:
                # 没有 MASK：整条不参与 loss（保持 -100）
                continue

            # 如果有多个 MASK：只监督第一个（防御性做法）
            pos = mask_pos[0].item()
            labels[i, pos] = target_ids[i]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def main():
    set_seed(SEED)

    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)

    # BertForMaskedLM 作为 BERT2
    base_mlm = BertForMaskedLM.from_pretrained(MODEL_NAME)

    # LoRA 配置（BERT 常见注入点：query/key/value + dense）
    lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="FEATURE_EXTRACTION",
    target_modules=["query", "key", "value", "dense"],
)


    model = get_peft_model(base_mlm, lora_config)
    model.print_trainable_parameters()

    dataset = Bert2JsonlDataset(TRAIN_JSONL)

    if len(dataset) == 0:
        raise RuntimeError(f"Dataset is empty: {TRAIN_JSONL}")

    # 切分训练/验证（可选）
    if VAL_RATIO > 0:
        val_size = max(1, int(len(dataset) * VAL_RATIO))
        train_size = len(dataset) - val_size
        train_ds, val_ds = random_split(dataset, [train_size, val_size])
        do_eval = True
    else:
        train_ds = dataset
        val_ds = None
        do_eval = False

    collator = MLMOneMaskCollator(tokenizer=tokenizer, max_length=MAX_LEN)

    args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,

    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,

    learning_rate=LR,
    warmup_ratio=WARMUP_RATIO,

    logging_steps=LOG_STEPS,
    save_steps=SAVE_STEPS,

    eval_strategy="no",          # 或 "steps"
    remove_unused_columns=False, # 🔥 必须加

    fp16=FP16,
    report_to="none",
)


    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds if do_eval else None,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    trainer.train()

    # 保存 LoRA adapter（以及 tokenizer）
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"\n✅ BERT2 LoRA MLM training finished. Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
