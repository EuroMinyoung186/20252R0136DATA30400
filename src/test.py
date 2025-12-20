import os
import csv
import torch
import argparse
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from document_encoder import DocumentEncoder
from class_encoder import ClassEncoderGNN, load_class_id_to_name
from text_matchin_network import MatchingNetwork
from hierarchy_helper import create_label_graph_without_root


# =========================
# Paths & Settings
# =========================
parser = argparse.ArgumentParser()
parser.add_argument("--base_dir", type=str)
parser.add_argument("--chek_dir", type=str)
parser.add_argument("--bert_emb_path", type=str)
parser.add_argument("--epoch", type=int)

args = parser.parse_args()

BASE_DIR = args.base_dir
CHEK_DIR = args.chek_dir
TEST_CORPUS_PATH = os.path.join(BASE_DIR, "test", "test_corpus.txt")
CLASS_TXT = os.path.join(BASE_DIR, "classes.txt")
HIERARCHY_PATH = os.path.join(BASE_DIR, "class_hierarchy.txt")
BERT_EMB_PATH = args.bert_emb_path

CHECKPOINT_DIR = os.path.join(CHEK_DIR, "checkpoints")
# self-training 마지막 epoch 번호 (훈련에서 저장한 거에 맞춰서 수정)
SELFTRAIN_EPOCH = args.epoch

DOC_CKPT = os.path.join(CHECKPOINT_DIR, f"doc_encoder_epoch{SELFTRAIN_EPOCH}.pt")
CLASS_CKPT = os.path.join(CHECKPOINT_DIR, f"class_encoder_epoch{SELFTRAIN_EPOCH}.pt")
MATCH_CKPT = os.path.join(CHECKPOINT_DIR, f"matching_net_epoch{SELFTRAIN_EPOCH}.pt")

SUBMISSION_PATH = "submission.csv"  # 결과 저장 위치
BATCH_SIZE = 64
MAX_SEQ_LEN = 400  # train 때 compute_Q에서 쓰던 길이와 맞춤


# =========================
# Test Dataset
# =========================

class TestDataset(Dataset):
    """
    test_corpus.txt : 각 줄이 "product_id\\ttext"
    """
    def __init__(self, corpus_path):
        self.pids = []
        self.texts = []
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t", 1)
                if len(parts) != 2:
                    continue
                pid, text = parts
                self.pids.append(pid)
                self.texts.append(text)

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, idx):
        return {
            "pid": self.pids[idx],
            "text": self.texts[idx],
        }


def collate_fn_test(batch):
    pids = [b["pid"] for b in batch]
    texts = [b["text"] for b in batch]
    return {"pid": pids, "text": texts}


# =========================
# Inference 함수
# =========================

def load_models(device):
    # 클래스/그래프 로드
    class_id_to_name = load_class_id_to_name(CLASS_TXT)
    num_classes = len(class_id_to_name)
    G = create_label_graph_without_root(HIERARCHY_PATH, num_classes)
    bert_emb_dict = torch.load(BERT_EMB_PATH, map_location="cpu")

    # 모델 생성
    doc_encoder = DocumentEncoder()
    class_encoder = ClassEncoderGNN(G, bert_emb_dict)
    match_net = MatchingNetwork()

    # 체크포인트 로드
    doc_encoder.load_state_dict(torch.load(DOC_CKPT, map_location=device), strict=False)
    class_encoder.load_state_dict(torch.load(CLASS_CKPT, map_location=device))
    match_net.load_state_dict(torch.load(MATCH_CKPT, map_location=device))

    doc_encoder.to(device)
    class_encoder.to(device)
    match_net.to(device)

    doc_encoder.eval()
    class_encoder.eval()
    match_net.eval()

    return doc_encoder, class_encoder, match_net, num_classes


def predict(device):
    # 모델 로드
    doc_encoder, class_encoder, match_net, num_classes = load_models(device)

    # 테스트 데이터셋/로더
    test_dataset = TestDataset(TEST_CORPUS_PATH)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn_test,
    )

    all_pids = []
    all_labels = []

    with torch.no_grad():
        # class embedding은 한 번만 계산
        all_class_embs = class_encoder().to(device)  # (N, D)

        for batch in tqdm(test_loader, desc="Predicting on test set"):
            texts = batch["text"]
            pids = batch["pid"]

            # BERT 토크나이즈 (train의 compute_Q와 동일 스타일)
            enc = doc_encoder.tokenizer(
                texts,
                return_tensors="pt",
                truncation=True,
                padding="max_length",
                max_length=400,
            ).to(device)

            doc_vecs = doc_encoder.bert(**enc).last_hidden_state[:, 0, :]  # (B, D)

            # match_net : (B, N) logits
            logits = match_net(doc_vecs, all_class_embs)  # (B, num_classes)

            # ✅ sigmoid만 추가: logits -> probabilities
            probs_batch = torch.sigmoid(logits).detach().cpu()  # (B, N)

            for i in range(probs_batch.size(0)):
                probs = probs_batch[i]  # (N,)

                # ------- 라벨 선택 규칙 -------
                # 1. 0.5 이상인 클래스 선택
                threshold = 0.5
                idxs = (probs >= threshold).nonzero(as_tuple=False).view(-1).tolist()

                # 2. 아무 것도 없으면 argmax 하나
                if len(idxs) == 0:
                    idxs = [int(torch.argmax(probs).item())]

                # 3. 3개보다 많으면 상위 3개만
                if len(idxs) > 3:
                    topk = torch.topk(probs, k=3).indices.tolist()
                    idxs = [int(x) for x in topk]

                # 정렬(선택사항)
                idxs = sorted(idxs)

                all_pids.append(pids[i])
                all_labels.append(idxs)

                print(idxs)

    return all_pids, all_labels


def save_submission(pids, labels, path):
    """
    pids: [pid1, pid2, ...]
    labels: [[l1, l2], [l3], ...]  각 샘플별 class index 리스트
    """
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "labels"])
        for pid, lab_list in zip(pids, labels):
            label_str = ",".join(map(str, lab_list))
            writer.writerow([pid, label_str])
    print(f"Submission saved to: {path}")
    print(f"Total samples: {len(pids)}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    pids, labels = predict(device)
    save_submission(pids, labels, SUBMISSION_PATH)


if __name__ == "__main__":
    main()
