# TrainDataset.py
import json
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer


class TrainDataset(Dataset):
    """
    Dataset for TaxoClass training (Stage 1).

    Input:
      - simple_core_class.jsonl : {"id", "core_classes"}
      - train_corpus.txt        : "id text"

    Only keeps samples with len(core_classes) > 0
    """

    def __init__(
        self,
        core_jsonl_path="/home/aikusrv02/NOT_A_NAME/autonomous_driving_ai_challenge/big_data/data3/simple_core_class.jsonl",
        corpus_txt_path="/home/aikusrv02/NOT_A_NAME/autonomous_driving_ai_challenge/big_data/Amazon_products/train/train_corpus.txt",
        max_length=400,
    ):
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.max_length = max_length

        # --------------------------------------------------
        # 1) Load corpus: id -> text
        # --------------------------------------------------
        id_to_text = {}
        with open(corpus_txt_path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                doc_id, text = line.strip().split(maxsplit=1)
                id_to_text[doc_id] = text

        # --------------------------------------------------
        # 2) Load core classes (JSONL)
        # --------------------------------------------------
        self.samples = []
        dropped = 0

        with open(core_jsonl_path, "r") as f:
            for line in f:
                if not line.strip():
                    continue

                obj = json.loads(line)
                doc_id = obj["id"]
                core_classes = obj["core_classes"]

                # ❗ core class 없는 샘플은 제거
                if not core_classes:
                    dropped += 1
                    continue

                # text 없는 경우도 제거 (안전)
                if doc_id not in id_to_text:
                    continue

                self.samples.append({
                    "id": doc_id,
                    "text": id_to_text[doc_id],
                    "core_classes": list(map(int, core_classes)),
                })

        print("✅ TrainDataset loaded")
        print(f" - total samples kept : {len(self.samples)}")
        print(f" - dropped (no core)  : {dropped}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        text = sample["text"]
        core_classes = sample["core_classes"]

        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "core_classes": core_classes,
            "idx": idx,            # self-training용 index
            "text": text,          # 디버그/분석용
        }
