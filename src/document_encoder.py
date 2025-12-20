# document_encoder.py
import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer


class DocumentEncoder(nn.Module):
    """
    문서 임베딩 추출용 BERT Encoder
    Dataset에서 이미 tokenized input을 받는 구조.
    """
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        # Stage1 학습에는 tokenizer가 필요 없지만, 추후 평가/분석용으로 유지
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]  # CLS
