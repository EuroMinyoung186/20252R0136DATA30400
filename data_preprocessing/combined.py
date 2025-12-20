import os
import json
import torch
import argparse
import torch.multiprocessing as mp
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

MODEL_NAME = "FacebookAI/roberta-large-mnli"
ENTAIL_BATCH_SIZE = 32         
DOC_WORD_LIMIT = 200           
ALPHA_TFIDF = 0.2              
USE_FP16 = True               
STORE_AS_LIST = True

parser = argparse.ArgumentParser()
parser.add_argument("--corpus_txt_path", type=str)
parser.add_argument("--class_path", type=str)
parser.add_argument("--tfidf_score_path", type=str)
parser.add_argument("--out_dir", type=str)
parser.add_argument("--n_process", type=int)

args = parser.parse_args()

NUM_WORKERS = args.n_process
GPU_IDS = list(range(NUM_WORKERS))

corpus_txt_path = args.corpus_txt_path
class_txt_path  = args.class_path
tfidf_score_path = args.tfidf_score_path
out_dir = args.out_dir #"/home/aikusrv02/autonomous_driving_ai_challenge/big_data/data3"
os.makedirs(out_dir, exist_ok=True)


def chunk_list(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

def truncate_text_to_word_limit(text, word_limit):
    words = text.split()
    if len(words) <= word_limit:
        return text
    return " ".join(words[:word_limit])

def write_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


@torch.no_grad()
def entailment_all_classes(model, tokenizer, premise_text, all_hypotheses, batch_size):
    """
    returns: list[float] length = num_classes
             each = P(entailment) from MNLI head
    """
    probs_all = []
    n = len(all_hypotheses)

    for start in range(0, n, batch_size):
        hyps = all_hypotheses[start:start+batch_size]
        premises = [premise_text] * len(hyps)

        inputs = tokenizer(
            premises,
            hyps,
            return_tensors="pt",
            truncation="only_first",
            padding=True
        ).to(model.device)

        if USE_FP16:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(**inputs).logits
        else:
            logits = model(**inputs).logits

        probs = torch.softmax(logits, dim=-1)[:, 2]  # entailment prob
        probs_all.extend(probs.detach().float().cpu().tolist())

    return probs_all


def build_tfidf_vector(tfidf_dict, num_classes):
    """
    tfidf_dict: { "0": score, "1": score, ... } or sparse subset
    return list length num_classes
    """
    if STORE_AS_LIST:
        vec = [0.0] * num_classes
        for k, v in tfidf_dict.items():
            try:
                cid = int(k)
                if 0 <= cid < num_classes:
                    vec[cid] = float(v)
            except:
                continue
        return vec
    else:
        return {str(i): float(tfidf_dict.get(str(i), 0.0)) for i in range(num_classes)}


def combine_scores(tfidf_vec, entail_vec, alpha):
    """
    both are list length num_classes (STORE_AS_LIST=True 기준)
    return combined list
    """
    if STORE_AS_LIST:
        return [alpha * tfidf_vec[i] + (1.0 - alpha) * entail_vec[i] for i in range(len(entail_vec))]
    else:
        combined = {}
        for k, v in entail_vec.items():
            t = float(tfidf_vec.get(k, 0.0))
            combined[k] = alpha * t + (1.0 - alpha) * float(v)
        return combined


def worker_process(worker_id, gpu_id, docs_chunk, class_names, tfidf_chunk, out_entail_path, out_combined_path):
    try:
        device = torch.device(f"cuda:{gpu_id}")
        print(f"[Worker {worker_id}] GPU {gpu_id} | docs={len(docs_chunk)}")

        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        if USE_FP16:
            model = model.half()
        all_hypotheses = [f"The topic of this text is {name.lower()}." for name in class_names]
        num_classes = len(class_names)

        open(out_entail_path, "w").close()
        open(out_combined_path, "w").close()

        for doc_dict in tqdm(docs_chunk, desc=f"Worker {worker_id}"):
            doc_id = doc_dict["id"]
            text = truncate_text_to_word_limit(doc_dict["text"], DOC_WORD_LIMIT)

            tfidf_dict = tfidf_chunk.get(doc_id, {})
            tfidf_vec = build_tfidf_vector(tfidf_dict, num_classes)

            entail_vec = entailment_all_classes(
                model=model,
                tokenizer=tokenizer,
                premise_text=text,
                all_hypotheses=all_hypotheses,
                batch_size=ENTAIL_BATCH_SIZE
            )

            combined_vec = combine_scores(tfidf_vec, entail_vec, ALPHA_TFIDF)

            if STORE_AS_LIST:
                write_jsonl(out_entail_path,   {"id": doc_id, "entailment_scores": entail_vec})
                write_jsonl(out_combined_path, {"id": doc_id, "combined_scores": combined_vec})
            else:
                raise ValueError("STORE_AS_LIST=False는 dict 변환 로직을 추가해야 합니다.")

        print(f"[Worker {worker_id}] Done. saved:\n - {out_entail_path}\n - {out_combined_path}")

    except Exception as e:
        print(f"[Worker {worker_id}] ERROR: {e}")

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    id_to_name = {}
    with open(class_txt_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            cid_str, cname = line.strip().split(maxsplit=1)
            cid = int(cid_str)
            id_to_name[cid] = cname.replace("_", " ")

    num_classes = max(id_to_name.keys()) + 1
    class_names = [id_to_name[i] for i in range(num_classes)]

    docs = []
    with open(corpus_txt_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            doc_id, text = line.strip().split(maxsplit=1)
            docs.append({"id": doc_id, "text": text})
    with open(tfidf_score_path, "r") as f:
        tfidf_scores_all = json.load(f)

    
    doc_chunks = list(chunk_list(docs, len(docs) // NUM_WORKERS + 1))

    processes = []
    for worker_id in range(NUM_WORKERS):
        gpu_id = GPU_IDS[worker_id]
        docs_chunk = doc_chunks[worker_id]

        tfidf_chunk = {d["id"]: tfidf_scores_all.get(d["id"], {}) for d in docs_chunk}

        out_entail_path = os.path.join(out_dir, f"entail_worker_{worker_id}.jsonl")
        out_combined_path = os.path.join(out_dir, f"combined_worker_{worker_id}.jsonl")

        p = mp.Process(
            target=worker_process,
            args=(worker_id, gpu_id, docs_chunk, class_names, tfidf_chunk, out_entail_path, out_combined_path)
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    
    final_entail = os.path.join(out_dir, "entail_all_train.jsonl")
    final_combined = os.path.join(out_dir, "combined_all_train.jsonl")

    with open(final_entail, "w") as fout:
        for worker_id in range(NUM_WORKERS):
            fpath = os.path.join(out_dir, f"entail_worker_{worker_id}.jsonl")
            with open(fpath, "r") as fin:
                for line in fin:
                    fout.write(line)

    with open(final_combined, "w") as fout:
        for worker_id in range(NUM_WORKERS):
            fpath = os.path.join(out_dir, f"combined_worker_{worker_id}.jsonl")
            with open(fpath, "r") as fin:
                for line in fin:
                    fout.write(line)

    print("✅ Final saved:")
    print(" -", final_entail)
    print(" -", final_combined)
