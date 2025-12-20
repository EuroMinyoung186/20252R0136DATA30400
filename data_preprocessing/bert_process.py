# bert_preprocess_simple.py
import torch
from transformers import BertModel, BertTokenizer
import argparse


@torch.no_grad()
def bert_precompute_embeddings(class_id_to_name, save_path="class_bert_embeddings_no_keywords.pt", device=None):
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased")

    # ✅ device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    bert = bert.to(device)

    # ✅ IMPORTANT: dropout OFF
    bert.eval()

    features = {}

    for cid, class_name in class_id_to_name.items():
        text = class_name.replace("_", " ")

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=16,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # (1, L, D)
        last_hidden = bert(**inputs).last_hidden_state

        # ✅ mean pooling with attention mask
        mask = inputs["attention_mask"].unsqueeze(-1).float()  # (1, L, 1)
        pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)  # (1, D)
        cls_vec = pooled.squeeze(0)  # (D,)

        # (선택) L2 normalize: matching이 dot-product라면 종종 도움이 됨
        # cls_vec = torch.nn.functional.normalize(cls_vec, p=2, dim=0)

        features[int(cid)] = cls_vec.detach().cpu()  # ✅ tensor로 저장

    torch.save(features, save_path)
    print(f"✅ Saved fixed BERT embeddings (eval+meanpool) → {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--class_txt_path", type=str)
    parser.add_argument("--save_path", type=str)

    args = parser.parse_args()
    class_txt_path = args.class_txt_path

    class_id_to_name = {}
    with open(class_txt_path, "r") as f:
        for line in f:
            cid, name = line.strip().split()
            class_id_to_name[int(cid)] = name

    bert_precompute_embeddings(
        class_id_to_name,
        save_path=args.save_path,
    )
