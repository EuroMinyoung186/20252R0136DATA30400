# text_matchin_network.py
import torch
import torch.nn as nn


class MatchingNetwork(nn.Module):
    """
    logits_ij = c_j^T B D_i
    doc_vecs: (B, D) or (D,)
    class_vecs: (N, D)
    return: logits (B, N) or (N,)
    """
    def __init__(self, hidden_dim=768):
        super().__init__()
        self.B = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, doc_vecs, class_vecs):
        single = False
        if doc_vecs.dim() == 1:
            doc_vecs = doc_vecs.unsqueeze(0)  # (1, D)
            single = True

        proj_docs = self.B(doc_vecs)          # (B, D)
        logits = proj_docs @ class_vecs.t()   # (B, N)

        if single:
            return logits.squeeze(0)          # (N,)
        return logits                         # (B, N)
