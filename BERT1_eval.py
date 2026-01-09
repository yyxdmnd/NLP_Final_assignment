import json
import os
import torch
import numpy as np
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast, BertForSequenceClassification
from peft import PeftModel


TEXT_COL  = "specific_dialogue_content"
ATGSL_TEXT_COL = "adversarial_text"
LABEL_COL = "is_fraud"
TEST_PATH = os.path.join("dataset", "test_data.jsonl")
ATGSL_SA_ATTACK_RESULTS_PATH = os.path.join("dataset", "atgsl_sa_attack_results.json")
MODEL_NAME = "hfl/chinese-bert-wwm-ext"
MAX_LEN = 256
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class JsonlDataset(Dataset):
    def __init__(self, path, tokenizer, input_name):
        self.data = []
        self.tokenizer = tokenizer
        self.input_name = input_name
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        enc = self.tokenizer(
            sample[self.input_name],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(sample[LABEL_COL], dtype=torch.long),
        }


class ATGSLSAJsonDataset(Dataset):
    def __init__(self, path, tokenizer, input_name):
        self.tokenizer = tokenizer
        self.input_name = input_name
        with open(path, "r", encoding="utf-8") as f:
            self.data = json.load(f)   # 🔥 关键：json.load

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        enc = self.tokenizer(
            sample[self.input_name],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(sample["label"], dtype=torch.long),
        }



@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    correct, total = 0, 0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        preds = torch.argmax(outputs.logits, dim=-1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return correct / total



tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
test_dataset = JsonlDataset(TEST_PATH, tokenizer, TEXT_COL)
atgsl_sa_data = ATGSLSAJsonDataset(ATGSL_SA_ATTACK_RESULTS_PATH, tokenizer, ATGSL_TEXT_COL)
test_loader = DataLoader(test_dataset, batch_size=16)
atgsl_sa_attack_loader = DataLoader(atgsl_sa_data, batch_size=16)

# 原始预训练模型
base_model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
).to(device)

base_acc = evaluate(base_model, test_loader, device)
print(f"Pretrained BERT accuracy: {base_acc:.4f}")


# 加载同一个 base model
base_model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

# 加载 LoRA adapter（指向 checkpoint 目录）
lora_model = PeftModel.from_pretrained(
    base_model,
    "./bert1_lora_fraud/checkpoint-5115"
)

lora_model = lora_model.to(device)

lora_acc = evaluate(lora_model, test_loader, device)
print(f"LoRA fine-tuned BERT accuracy: {lora_acc:.4f}")

atgsl_sa_acc = evaluate(lora_model, atgsl_sa_attack_loader, device)
print(f"LoRA fine-tuned BERT on ATGSL_SA accuracy: {atgsl_sa_acc:.4f}")
