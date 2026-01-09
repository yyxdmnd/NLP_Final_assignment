import os
import pandas as pd
import json

# Paths to existing processed files
train_raw_path = os.path.join("dataset", "训练集结果.csv")
test_raw_path = os.path.join("dataset", "测试集结果.csv")

text_col = "specific_dialogue_content"
label_col = "is_fraud"

def to_int_label(x):
    """将标签转为 0 或 1 """
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, (int, float)) and x in (0, 1):
        return int(x)
    s = str(x).strip().lower()
    if s in ("true", "1", "yes", "y"):
        return 1
    if s in ("false", "0", "no", "n"):
        return 0
    return None

def clean_csv_to_jsonl(csv_path: str, jsonl_path: str):
    """对CSV文件进行数据清洗，删去缺少标签的样本"""
    df = pd.read_csv(csv_path)

    # keep only needed columns
    df = df[[text_col, label_col]].copy()

    # drop missing text/label
    df = df.dropna(subset=[text_col, label_col]).copy()

    # normalize label
    df[label_col] = df[label_col].apply(to_int_label)
    df = df.dropna(subset=[label_col]).copy()
    df[label_col] = df[label_col].astype(int)

    # write jsonl
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            obj = {
                text_col: row[text_col],
                label_col: int(row[label_col]),
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    return df

train_clean = clean_csv_to_jsonl(train_raw_path, os.path.join("dataset", "train_data.jsonl"))
test_clean  = clean_csv_to_jsonl(test_raw_path,  os.path.join("dataset", "test_data.jsonl"))

print("train:", len(train_clean), train_clean[label_col].value_counts().to_dict())
print("test :", len(test_clean),  test_clean[label_col].value_counts().to_dict())
