# class_encoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_class_id_to_name(
    class_txt_path="/home/aikusrv02/autonomous_driving_ai_challenge/big_data/Amazon_products/classes.txt"
):
    class_id_to_name = {}
    with open(class_txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                class_id = int(parts[0])
                class_name = parts[1]
                class_id_to_name[class_id] = class_name
    return class_id_to_name


class ClassEncoderGCN(nn.Module):
    """
    Taxonomy-aware GCN class encoder (sparse A_hat).
    h^{l+1} = ReLU( A_hat h^l W^l ) + h^l

    ✅ Change:
      - initial class features are now learnable via nn.Embedding
    """

    def __init__(
        self,
        graph,
        bert_emb_dict,
        hidden_dim=768,
        gcn_layers=2,
        dropout=0.1,
    ):
        super().__init__()

        self.G = graph
        self.hidden_dim = hidden_dim
        self.L = gcn_layers
        self.dropout = dropout

        # ---- Initial class features (h^0) : learnable ----
        # bert_emb_dict가 {0..N-1} contiguous 라는 가정이면 len()로 충분
        # 조금 더 안전하게 max key + 1로 잡음
        num_classes = max(bert_emb_dict.keys()) + 1
        init_feats = torch.stack([bert_emb_dict[i] for i in range(num_classes)]).float()  # (N, D)

        self.class_emb = nn.Embedding(num_classes, hidden_dim)
        with torch.no_grad():
            self.class_emb.weight.copy_(init_feats)  # ✅ init from BERT embeddings

        # ---- GCN layers ----
        self.linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(gcn_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(gcn_layers)])

        # ---- Sparse normalized adjacency ----
        self.register_buffer("A_hat", self._build_norm_adj_sparse(num_classes))

    def _build_norm_adj_sparse(self, num_classes: int) -> torch.Tensor:
        """
        Build A_hat = D^{-1/2} (A + I) D^{-1/2} as sparse COO tensor.

        We treat taxonomy as undirected for GCN:
          for each directed edge u->v, we add (u,v) and (v,u).
        """
        edge_set = set()
        for u, v in self.G.edges:
            u = int(u); v = int(v)
            edge_set.add((u, v))
            edge_set.add((v, u))

        for i in range(num_classes):
            edge_set.add((i, i))

        rows = torch.tensor([e[0] for e in edge_set], dtype=torch.long)
        cols = torch.tensor([e[1] for e in edge_set], dtype=torch.long)

        deg = torch.bincount(rows, minlength=num_classes).float()  # (N,)
        vals = 1.0 / torch.sqrt(deg[rows] * deg[cols] + 1e-12)

        indices = torch.stack([rows, cols], dim=0)  # (2, E)
        A_hat = torch.sparse_coo_tensor(indices, vals, (num_classes, num_classes)).coalesce()
        return A_hat

    def forward(self):
        # ✅ learnable initial features
        H = self.class_emb.weight  # (N, D)

        for l in range(self.L):
            X = self.linears[l](H)                 # (N, D)
            H_new = torch.sparse.mm(self.A_hat, X) # (N, D)
            H_new = self.norms[l](H_new)
            H_new = F.relu(H_new)
            H_new = F.dropout(H_new, p=self.dropout, training=self.training)
            H = H + H_new                          # residual

        return H


# ---- 기존 코드 호환용 alias ----
ClassEncoderGNN = ClassEncoderGCN
