import json
import os
import torch
import numpy as np
from torch.utils.data import Dataset
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model

# ========= 配置 =========
TRAIN_PATH = os.path.join("dataset", "train_data.jsonl")
TEST_PATH  = os.path.join("dataset", "test_data.jsonl")
TEXT_COL   = "specific_dialogue_content"
LABEL_COL  = "is_fraud"
MODEL_NAME = "hfl/chinese-bert-wwm-ext"
MAX_LEN    = 256
# ========================


class JsonlDataset(Dataset):
    def __init__(self, path, tokenizer):
        self.data = []
        self.tokenizer = tokenizer
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        enc = self.tokenizer(
            sample[TEXT_COL],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
        )
        return {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(sample[LABEL_COL], dtype=torch.long),
        }


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = (preds == labels).mean()
    return {"accuracy": acc}


def main():
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)

    base_model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    # ====== LoRA 配置 ======
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
        task_type="SEQ_CLS",
        target_modules=["query", "value"]  # BERT attention
    )

    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()
    # =======================

    train_ds = JsonlDataset(TRAIN_PATH, tokenizer)
    test_ds  = JsonlDataset(TEST_PATH, tokenizer)

    args = TrainingArguments(
        output_dir="./bert1_lora_fraud",
        eval_strategy="epoch",  # ✅ 新名字
        save_strategy="epoch",
        learning_rate=2e-4,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        logging_steps=100,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    result = trainer.evaluate()
    print("Final evaluation:", result)


if __name__ == "__main__":
    main()
