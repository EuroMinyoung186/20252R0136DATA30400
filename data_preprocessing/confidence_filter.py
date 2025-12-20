import json
import random
import argparse
import numpy as np
from tqdm import tqdm


SEED = 1234
random.seed(SEED)

TOPK = 5
CAP = 4
Q_BASELINE = 0.5            
Q_GATE = 0.7                  
SAMPLE_PER_CLASS_BASE = 8192  
SAMPLE_PER_CLASS_GATE = 8192  

parser = argparse.ArgumentParser()
parser.add_argument("--input_path", type=str)
parser.add_argument("--output_path", type=str)
parser.add_argument("--baseline_path", type=str)
parser.add_argument("--gate_path", type=str)

args = parser.parse_args()

INPUT_PATH  = args.input_path
OUTPUT_PATH = args.output_path

BASELINE_PATH = args.baseline_path
GATE_PATH     = args.gate_path

with open(INPUT_PATH, "r") as f:
    first = None
    for line in f:
        if line.strip():
            first = json.loads(line)
            break
assert first is not None
num_classes = len(first["combined_scores"])
print("num_classes =", num_classes)

# ============================================================
# Pass 1: 클래스 baseline(b[c]) 추정 (전체 문서 기준 median)
# ============================================================
base_samples = [[] for _ in range(num_classes)]
base_counts  = [0] * num_classes

with open(INPUT_PATH, "r") as fin:
    for line in tqdm(fin, desc="Pass1: estimate class baseline (median)"):
        if not line.strip():
            continue
        obj = json.loads(line)
        scores = obj["combined_scores"]
        if len(scores) != num_classes:
            raise ValueError("score length mismatch")

        for c, s in enumerate(scores):
            s = float(s)
            base_counts[c] += 1
            arr = base_samples[c]
            if len(arr) < SAMPLE_PER_CLASS_BASE:
                arr.append(s)
            else:
                j = random.randrange(base_counts[c])
                if j < SAMPLE_PER_CLASS_BASE:
                    arr[j] = s

baseline = [float(np.quantile(np.asarray(base_samples[c], dtype=np.float32), Q_BASELINE))
            for c in range(num_classes)]
baseline_np = np.asarray(baseline, dtype=np.float32)

with open(BASELINE_PATH, "w") as f:
    json.dump(
        {
            "q_baseline": Q_BASELINE,
            "sample_per_class": SAMPLE_PER_CLASS_BASE,
            "baseline": baseline
        },
        f,
        ensure_ascii=False
    )
print("saved baseline:", BASELINE_PATH)

# ============================================================
# Pass 2: conf 기준 top-5 뽑아서, "그 class가 top-5일 때의 p" 분포로 gate(q70) 추정
# ============================================================
gate_samples = [[] for _ in range(num_classes)]
gate_counts  = [0] * num_classes

with open(INPUT_PATH, "r") as fin:
    for line in tqdm(fin, desc="Pass2: collect per-class p when in top5(conf)"):
        if not line.strip():
            continue
        obj = json.loads(line)
        p = np.asarray(obj["combined_scores"], dtype=np.float32)
        if p.size != num_classes:
            raise ValueError("score length mismatch")

        conf = p - baseline_np

        if num_classes <= TOPK:
            top_idx = np.argsort(conf)[::-1]
        else:
            top_idx = np.argpartition(conf, -TOPK)[-TOPK:]
            top_idx = top_idx[np.argsort(conf[top_idx])[::-1]]

        for c in top_idx.tolist():
            s = float(p[c])
            gate_counts[c] += 1
            arr = gate_samples[c]
            if len(arr) < SAMPLE_PER_CLASS_GATE:
                arr.append(s)
            else:
                j = random.randrange(gate_counts[c])
                if j < SAMPLE_PER_CLASS_GATE:
                    arr[j] = s

class_gate = []
no_support = 0
for c in range(num_classes):
    if len(gate_samples[c]) == 0:
        class_gate.append(float("inf"))
        no_support += 1
    else:
        class_gate.append(float(np.quantile(np.asarray(gate_samples[c], dtype=np.float32), Q_GATE)))

with open(GATE_PATH, "w") as f:
    json.dump(
        {
            "topk": TOPK,
            "cap": CAP,
            "q_gate": Q_GATE,
            "no_support_classes": no_support,
            "sample_per_class": SAMPLE_PER_CLASS_GATE,
            "class_gate": class_gate
        },
        f,
        ensure_ascii=False
    )
print("saved gate:", GATE_PATH, "| no_support_classes:", no_support)

class_gate_np = np.asarray(class_gate, dtype=np.float32)
num_docs = 0
num_with_core = 0
empty_docs = 0

with open(INPUT_PATH, "r") as fin, open(OUTPUT_PATH, "w") as fout:
    for line in tqdm(fin, desc="Pass3: write core"):
        if not line.strip():
            continue
        obj = json.loads(line)
        doc_id = obj["id"]
        p = np.asarray(obj["combined_scores"], dtype=np.float32)
        if p.size != num_classes:
            raise ValueError("score length mismatch")

        conf = p - baseline_np

        if num_classes <= TOPK:
            top_idx = np.argsort(conf)[::-1]
        else:
            top_idx = np.argpartition(conf, -TOPK)[-TOPK:]
            top_idx = top_idx[np.argsort(conf[top_idx])[::-1]]

        kept = []
        for c in top_idx.tolist():
            if float(p[c]) >= float(class_gate_np[c]):
                kept.append(c)

        if len(kept) > CAP:
            kept = kept[:CAP]

        if len(kept) == 0:
            empty_docs += 1
        else:
            num_with_core += 1

        fout.write(json.dumps({"id": doc_id, "core_classes": kept}, ensure_ascii=False) + "\n")
        num_docs += 1

print("✅ Done")
print(" - output:", OUTPUT_PATH)
print(" - total docs:", num_docs)
print(" - docs with ≥1 core:", num_with_core)
print(" - empty core docs:", empty_docs)
