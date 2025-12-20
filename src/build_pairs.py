# build_pairs.py
import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional
import networkx as nx


def precompute_anc_desc(G, num_classes):
    ancestors = [list(nx.ancestors(G, i)) for i in range(num_classes)]
    descendants = [list(nx.descendants(G, i)) for i in range(num_classes)]
    return ancestors, descendants


def build_pos_neg_sets_fast(
    core_classes: List[int],
    parents: List[List[int]],
    children: List[List[int]],
    num_classes: int,
    neg_k: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[List[int], List[int]]:
    """
    Positive: core + parents(core)
    Negative: all - pos - children(core)

    neg_k:
      - None  : full negative (느림)
      - int   : negative sampling (추천)
    """
    if not core_classes:
        return [], []

    pos = set(core_classes)
    for c in core_classes:
        pos.update(parents[c])

    forbidden = set(pos)
    for c in core_classes:
        forbidden.update(children[c])

    if neg_k is None:
        neg = [cid for cid in range(num_classes) if cid not in forbidden]
        return list(pos), neg

    neg: List[int] = []
    while len(neg) < neg_k:
        cand = torch.randint(0, num_classes, (neg_k * 4,), generator=generator).tolist()
        for x in cand:
            if x not in forbidden:
                neg.append(x)
                if len(neg) >= neg_k:
                    break

    return list(pos), neg[:neg_k]


def taxoclass_loss_batch_fast(
    doc_vecs: torch.Tensor,     # (B, D)
    class_encoder,              # callable -> (N, D)
    match_net,                  # returns logits (not sigmoid)
    pos_sets: List[List[int]],
    neg_sets: List[List[int]],
) -> torch.Tensor:
    """
    Stable + efficient:
      - MatchingNetwork는 logits 반환
      - loss는 BCEWithLogits 형태 (binary_cross_entropy_with_logits) 사용
    """
    device = doc_vecs.device

    all_class_embs = class_encoder()  # (N, D)

    losses = []
    for i, (pos_set, neg_set) in enumerate(zip(pos_sets, neg_sets)):
        if (not pos_set) and (not neg_set):
            continue

        doc_vec = doc_vecs[i]  # (D,)

        # pos
        if pos_set:
            pos_idx = torch.as_tensor(pos_set, device=device, dtype=torch.long)
            pos_embs = all_class_embs.index_select(0, pos_idx)  # (P, D)
            pos_logits = match_net(doc_vec, pos_embs)           # (P,)
            pos_loss = F.binary_cross_entropy_with_logits(
                pos_logits, torch.ones_like(pos_logits), reduction="sum"
            )
            pos_cnt = pos_logits.numel()
        else:
            pos_loss = torch.tensor(0.0, device=device)
            pos_cnt = 0

        # neg
        if neg_set:
            neg_idx = torch.as_tensor(neg_set, device=device, dtype=torch.long)
            neg_embs = all_class_embs.index_select(0, neg_idx)  # (K, D)
            neg_logits = match_net(doc_vec, neg_embs)           # (K,)
            neg_loss = F.binary_cross_entropy_with_logits(
                neg_logits, torch.zeros_like(neg_logits), reduction="sum"
            )
            neg_cnt = neg_logits.numel()
        else:
            neg_loss = torch.tensor(0.0, device=device)
            neg_cnt = 0

        denom = max(pos_cnt + neg_cnt, 1)
        losses.append((pos_loss + neg_loss) / denom)

    if not losses:
        return torch.tensor(0.0, device=device, requires_grad=True)

    return torch.stack(losses).mean()
