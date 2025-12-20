import os
import re
import json
import math
from tqdm import tqdm
from multiprocessing import Pool
from collections import Counter, defaultdict
import argparse

K1 = 1.5
B = 0.75

INCLUDE_CLASS_NAME_IN_QUERY = True
DENSE_OUTPUT = True  
PHRASE_BOOST = 2.0
SIGMOID_TAU = 3.0 
TOKEN_RE = re.compile(r"[a-z0-9]+") 

parser = argparse.ArgumentParser()
parser.add_argument("--keyword_path", type=str)
parser.add_argument("--class_path", type=str)
parser.add_argument("--train_document_path", type=str)
parser.add_argument("--train_output_path", type=str)
parser.add_argument("--n_process", type=int)

args = parser.parse_args()

keyword_path = args.keyword_path
class_path = args.class_path
train_document_path = args.train_document_path
train_output_path = args.train_output_path
N_PROCESSES = args.n_process

def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())

# ---- stable sigmoid ----
def sigmoid(x: float) -> float:
    # overflow 방지
    if x >= 50:
        return 1.0
    if x <= -50:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))

def bm25_to_prior(score: float, tau: float) -> float:
    """
    score >= 0 가정 (우리 IDF 정의에서 성립)
    단순 sigmoid(score/tau)는 score=0 -> 0.5 문제라,
    0->0, 큰 값->1 되도록 재스케일.
    """
    s = sigmoid(score / max(tau, 1e-9))          # in (0.5, 1] for score>=0
    p = 2.0 * (s - 0.5)                          # in [0, 1)
    # 수치 오차 clip
    if p < 0.0:
        return 0.0
    if p > 1.0:
        return 1.0
    return p

def extract_documents(path):
    docs = []
    with open(path, 'r') as f:
        for line in f:
            if line.strip():
                doc_id, text = line.strip().split(maxsplit=1)
                docs.append({"id": doc_id, "text": text})
    return docs

def extract_class_keyword():
    class_keyword = {}
    with open(keyword_path, 'r') as f:
        for line in f:
            if ':' not in line:
                continue
            class_name, keywords = line.strip().split(':', 1)
            class_name = class_name.strip().replace("_", " ")
            keyword_list = [
                k.replace("_", " ").strip().lower()
                for k in keywords.split(',') if k.strip()
            ]
            class_keyword[class_name] = keyword_list
    return class_keyword

def get_class_to_id():
    class_to_id = {}
    id_to_class = {}
    with open(class_path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            class_id, class_name = line.strip().split(maxsplit=1)
            class_name = class_name.replace("_", " ")
            class_to_id[class_name.strip()] = int(class_id)
            id_to_class[int(class_id)] = class_name.strip()
    return class_to_id, id_to_class

def build_class_queries(class_keyword, class_to_id, include_class_name_in_query=True):
    class_qtf = {}
    phrase_set = set()
    max_ngram = 1

    for class_name, keywords in class_keyword.items():
        if class_name not in class_to_id:
            continue
        cid = class_to_id[class_name]

        terms = []

        if include_class_name_in_query:
            cn_tokens = tokenize(class_name)
            terms.extend(cn_tokens)
            if len(cn_tokens) >= 2:
                phrase = "_".join(cn_tokens)      # 내부 표현용 '_' (corpus에 없어도 됨)
                phrase_set.add(phrase)
                max_ngram = max(max_ngram, len(cn_tokens))
                terms.append(phrase)

        for kw in keywords:
            kw_tokens = tokenize(kw)
            if not kw_tokens:
                continue
            terms.extend(kw_tokens)

            if len(kw_tokens) >= 2:
                phrase = "_".join(kw_tokens)
                phrase_set.add(phrase)
                max_ngram = max(max_ngram, len(kw_tokens))
                terms.append(phrase)

        class_qtf[cid] = Counter(terms)

    all_cids = sorted(class_qtf.keys())

    global_terms = set()
    for qtf in class_qtf.values():
        global_terms.update(qtf.keys())

    postings = defaultdict(list)
    for cid, qtf in class_qtf.items():
        for term, cnt in qtf.items():
            postings[term].append((cid, cnt))

    return all_cids, postings, phrase_set, max_ngram, global_terms

# ==========================
# 🧠 문서 TF 계산 (global_terms/phrase_set만)
# ==========================
def doc_term_freq(doc_text, global_terms, phrase_set, max_ngram):
    """
    dl은 unigram token 길이만 사용 (BM25 정석)
    phrase token은 TF에만 추가, dl에는 미포함
    """
    base_tokens = tokenize(doc_text)
    dl = len(base_tokens)

    tf = Counter()
    for t in base_tokens:
        if t in global_terms:
            tf[t] += 1

    # phrase n-gram(연속 토큰) exact-ish 매칭
    if phrase_set and max_ngram >= 2 and len(base_tokens) >= 2:
        L = len(base_tokens)
        for n in range(2, max_ngram + 1):
            if L < n:
                break
            for i in range(0, L - n + 1):
                phrase = "_".join(base_tokens[i:i+n])
                if phrase in phrase_set and phrase in global_terms:
                    tf[phrase] += 1

    return tf, dl

# ==========================
# ✅ BM25 통계(IDF, avgdl) 계산
# ==========================
G_TERMS = None
G_PHRASES = None
G_MAXN = None

def _init_df_worker(global_terms, phrase_set, max_ngram):
    global G_TERMS, G_PHRASES, G_MAXN
    G_TERMS = global_terms
    G_PHRASES = phrase_set
    G_MAXN = max_ngram

def df_worker(docs_chunk):
    df = Counter()
    total_dl = 0
    n = 0
    for doc in docs_chunk:
        tf, dl = doc_term_freq(doc["text"], G_TERMS, G_PHRASES, G_MAXN)
        total_dl += dl
        n += 1
        for term in tf.keys():
            df[term] += 1
    return df, total_dl, n

def build_bm25_stats(docs, global_terms, phrase_set, max_ngram, n_processes=8):
    chunk_size = math.ceil(len(docs) / n_processes)
    chunks = [docs[i:i+chunk_size] for i in range(0, len(docs), chunk_size)]

    merged_df = Counter()
    total_dl = 0
    N = 0

    with Pool(processes=n_processes, initializer=_init_df_worker,
              initargs=(global_terms, phrase_set, max_ngram)) as pool:
        for df_c, dl_c, n_c in tqdm(pool.imap_unordered(df_worker, chunks),
                                    total=len(chunks), desc="BM25 DF 통계 계산(TRAIN)"):
            merged_df.update(df_c)
            total_dl += dl_c
            N += n_c

    avgdl = total_dl / max(N, 1)

    # BM25Okapi style IDF (항상 양수)
    idf = {}
    for term in global_terms:
        df_t = merged_df.get(term, 0)
        idf[term] = math.log(1.0 + (N - df_t + 0.5) / (df_t + 0.5))

    return idf, avgdl, N

# ==========================
# ✅ BM25 점수 계산 (phrase boost + sigmoid prior 저장)
# ==========================
S_IDF = None
S_AVGDL = None
S_POSTINGS = None
S_ALL_CIDS = None
S_K1 = None
S_B = None
S_TERMS = None
S_PHRASES = None
S_MAXN = None
S_DENSE = None
S_TAU = None
S_PHRASE_BOOST = None

def _init_score_worker(idf, avgdl, postings, all_cids, global_terms, phrase_set, max_ngram,
                      k1, b, dense_output, tau, phrase_boost):
    global S_IDF, S_AVGDL, S_POSTINGS, S_ALL_CIDS, S_K1, S_B, S_TERMS, S_PHRASES, S_MAXN, S_DENSE, S_TAU, S_PHRASE_BOOST
    S_IDF = idf
    S_AVGDL = avgdl
    S_POSTINGS = postings
    S_ALL_CIDS = all_cids
    S_K1 = k1
    S_B = b
    S_TERMS = global_terms
    S_PHRASES = phrase_set
    S_MAXN = max_ngram
    S_DENSE = dense_output
    S_TAU = tau
    S_PHRASE_BOOST = phrase_boost

def score_chunk_worker(docs_chunk):
    out = {}
    for doc in docs_chunk:
        doc_id = doc["id"]
        tf, dl = doc_term_freq(doc["text"], S_TERMS, S_PHRASES, S_MAXN)

        norm = S_K1 * (1.0 - S_B + S_B * (dl / max(S_AVGDL, 1e-9)))

        term_weight = {}
        for term, f in tf.items():
            idf_t = S_IDF.get(term, 0.0)
            if idf_t <= 0.0:
                continue
            denom = f + norm
            term_weight[term] = idf_t * (f * (S_K1 + 1.0)) / max(denom, 1e-9)

        class_scores = defaultdict(float)
        for term, w in term_weight.items():
            boost = S_PHRASE_BOOST if "_" in term else 1.0  # phrase면 더 세게
            for cid, qtf in S_POSTINGS.get(term, []):
                class_scores[cid] += (w * qtf * boost)

        # ✅ 저장 시점에 (0,1) prior로 변환
        if S_DENSE:
            out[doc_id] = {
                str(cid): float(bm25_to_prior(class_scores.get(cid, 0.0), S_TAU))
                for cid in S_ALL_CIDS
            }
        else:
            out[doc_id] = {
                str(cid): float(bm25_to_prior(v, S_TAU))
                for cid, v in class_scores.items()
                if v != 0.0
            }

    return out

def bm25_score_train(docs, idf, avgdl, postings, all_cids, global_terms, phrase_set, max_ngram,
                     n_processes=8, k1=1.5, b=0.75, dense_output=True, tau=3.0, phrase_boost=2.0):
    chunk_size = math.ceil(len(docs) / n_processes)
    chunks = [docs[i:i+chunk_size] for i in range(0, len(docs), chunk_size)]

    merged = {}
    with Pool(processes=n_processes, initializer=_init_score_worker,
              initargs=(idf, avgdl, postings, all_cids, global_terms, phrase_set, max_ngram,
                        k1, b, dense_output, tau, phrase_boost)) as pool:
        for chunk_res in tqdm(pool.imap_unordered(score_chunk_worker, chunks),
                              total=len(chunks), desc="BM25 점수 계산(TRAIN)"):
            merged.update(chunk_res)

    return merged

# ==========================
# 🏁 MAIN (TRAIN만)
# ==========================
if __name__ == "__main__":
    print("🔹 로딩 중...")
    train_docs = extract_documents(train_document_path)
    class_keyword = extract_class_keyword()
    class_to_id, id_to_class = get_class_to_id()

    class_keyword = {k: v for k, v in class_keyword.items() if k in class_to_id}

    all_cids, postings, phrase_set, max_ngram, global_terms = build_class_queries(
        class_keyword, class_to_id, include_class_name_in_query=INCLUDE_CLASS_NAME_IN_QUERY
    )
    print(f"✅ classes(query)={len(all_cids)}, global_terms={len(global_terms)}, max_ngram={max_ngram}")
    print(f"✅ phrase_boost={PHRASE_BOOST}, sigmoid_tau={SIGMOID_TAU}, dense_output={DENSE_OUTPUT}")

    print("🔹 BM25 통계(IDF, avgdl) 계산: TRAIN 코퍼스 기준")
    idf, avgdl, N = build_bm25_stats(
        train_docs, global_terms, phrase_set, max_ngram, n_processes=N_PROCESSES
    )
    print(f"✅ TRAIN stats: N={N}, avgdl={avgdl:.2f}")

    print("🔹 TRAIN BM25 점수 계산 (prior로 변환하여 저장)")
    train_results = bm25_score_train(
        train_docs, idf, avgdl, postings, all_cids, global_terms, phrase_set, max_ngram,
        n_processes=N_PROCESSES, k1=K1, b=B,
        dense_output=DENSE_OUTPUT,
        tau=SIGMOID_TAU,
        phrase_boost=PHRASE_BOOST
    )

    os.makedirs(os.path.dirname(train_output_path), exist_ok=True)
    with open(train_output_path, "w") as f:
        json.dump(train_results, f, indent=2)

    print(f"✅ Train 결과 저장 완료: {train_output_path}")
    if not DENSE_OUTPUT:
        print("⚠️ sparse 저장이면 downstream에서 scores.get(str(cid), 0.0)로 접근하세요.")
