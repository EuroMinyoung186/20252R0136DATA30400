# train.py
import os
import torch
import argparse
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from build_pairs import precompute_anc_desc, build_pos_neg_sets_fast, taxoclass_loss_batch_fast
from document_encoder import DocumentEncoder
from class_encoder import ClassEncoderGCN, load_class_id_to_name
from text_matchin_network import MatchingNetwork
from hierarchy_helper import create_label_graph_without_root
from TrainDataset import TrainDataset


# ---------------- Collate function (batch 처리용) ----------------
def collate_fn(batch):
    input_ids = torch.stack([b["input_ids"] for b in batch])
    attention_mask = torch.stack([b["attention_mask"] for b in batch])
    core_classes = [b["core_classes"] for b in batch]

    # Stage 1만 쓰면 idx/text는 필요 없지만 dataset이 가지고 있으면 유지 가능
    idx = [b.get("idx", -1) for b in batch]
    text = [b.get("text", "") for b in batch]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "core_classes": core_classes,
        "idx": idx,
        "text": text,
    }


def train_taxoclass_ddp(
    model_components,
    dataset,
    num_classes: int,
    parents,
    children,
    num_epochs=20,
    batch_size=16,
    neg_k=40,     # None이면 full negative (느림)
    lr_bert=2e-5,
    lr_others=1e-4,
    device="cuda",
    rank=0,
    world_size=1,
    save_dir="/home/aikusrv02/autonomous_driving_ai_challenge/big_data/data3/checkpoints_filter",
):
    doc_encoder, class_encoder, match_net = model_components

    # ---------- DDP 래핑 ----------
    doc_encoder = DDP(doc_encoder.to(device), device_ids=[rank], find_unused_parameters=True)
    class_encoder = class_encoder.to(device) #DDP(class_encoder.to(device), device_ids=[rank], find_unused_parameters=True)
    match_net = DDP(match_net.to(device), device_ids=[rank], find_unused_parameters=True)

    # ---------- Optimizer ----------
    optimizer = torch.optim.AdamW(
        [
            {"params": doc_encoder.module.bert.parameters(), "lr": lr_bert},
            {"params": list(class_encoder.parameters()) + list(match_net.module.parameters()), "lr": lr_others},
        ]
    )

    # ---------- Sampler / Loader ----------
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    # rank별 neg-sampling 재현성(선택)
    base_seed = 1234
    gen = torch.Generator(device="cpu")
    gen.manual_seed(base_seed + rank)

    if rank == 0:
        print("🔹 Stage 1 only (FAST): Supervised training (Eq. 8)")
        print(f"   - neg_k = {neg_k}")

    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)
        gen.manual_seed(base_seed + rank + epoch * 1000)

        total_loss = 0.0
        step_count = 0

        for it, batch in enumerate(
            tqdm(loader, disable=(rank != 0), desc=f"[Rank {rank}] Epoch {epoch+1}/{num_epochs}")
        ):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            core_classes_list = batch["core_classes"]

            # empty core_classes 제거
            valid_indices = [i for i, c in enumerate(core_classes_list) if len(c) > 0]
            if len(valid_indices) == 0:
                continue

            input_ids = input_ids[valid_indices]
            attention_mask = attention_mask[valid_indices]
            core_classes_list = [core_classes_list[i] for i in valid_indices]

            # doc vecs: (B, D)
            doc_vecs = doc_encoder(input_ids, attention_mask)

            # pos/neg sets (FAST)
            pos_sets, neg_sets = [], []
            for core_classes in core_classes_list:
                pos_set, neg_set = build_pos_neg_sets_fast(
                    core_classes=core_classes,
                    parents=parents,
                    children=children,
                    num_classes=num_classes,
                    neg_k=neg_k,
                    generator=gen,
                )
                pos_sets.append(pos_set)
                neg_sets.append(neg_set)

            loss = taxoclass_loss_batch_fast(
                doc_vecs,
                class_encoder,
                match_net.module,
                pos_sets,
                neg_sets,
            )

            # 0 loss면 skip (거의 안 뜸)
            if torch.is_tensor(loss) and float(loss.detach().item()) == 0.0:
                if rank == 0:
                    print("⚠️ loss==0 발생: skip")
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            step_count += 1

            if (it + 1) % 10 == 0 and rank == 0:
                print(f"Loss : {float(loss.item()):.6f}")

        dist.barrier()

        if rank == 0:
            avg = total_loss / max(step_count, 1)
            print(f"✅ Epoch {epoch+1} done (avg loss {avg:.6f})")

            os.makedirs(save_dir, exist_ok=True)
            torch.save(doc_encoder.module.state_dict(), os.path.join(save_dir, f"doc_encoder_epoch{epoch+1}.pt"))
            torch.save(class_encoder.state_dict(), os.path.join(save_dir, f"class_encoder_epoch{epoch+1}.pt"))
            torch.save(match_net.module.state_dict(), os.path.join(save_dir, f"matching_net_epoch{epoch+1}.pt"))
            print(f"💾 Saved checkpoint to {save_dir}")

    dist.destroy_process_group()

parser = argparse.ArgumentParser()
parser.add_argument("--class_txt", type=str)
parser.add_argument("--hierarchy_path", type=str)
parser.add_argument("--bert_emb_path", type=str)
parser.add_argument("--core_jsonl_path", type=str)
parser.add_argument("--save_dir", type=str)

args = parser.parse_args()

# ---------------- main() ----------------
def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    # paths
    class_txt = args.class_txt
    hierarchy_path = args.hierarchy_path
    bert_emb_path = args.bert_emb_path
    core_jsonl_path = args.core_jsonl_path

    if rank == 0:
        print("🔹 Loading resources...")

    dataset = TrainDataset(core_jsonl_path = core_jsonl_path)
    class_id_to_name = load_class_id_to_name(class_txt)
    num_classes = len(class_id_to_name)

    G = create_label_graph_without_root(hierarchy_path, num_classes)
    parents, children = precompute_anc_desc(G, num_classes)

    bert_emb_dict = torch.load(bert_emb_path, map_location="cpu")

    # Model init
    doc_encoder = DocumentEncoder()
    class_encoder = ClassEncoderGCN(G, bert_emb_dict)   # ✅ GCN 사용
    match_net = MatchingNetwork()

    train_taxoclass_ddp(
        (doc_encoder, class_encoder, match_net),
        dataset=dataset,
        num_classes=num_classes,
        parents=parents,
        children=children,
        num_epochs=20,
        batch_size=16,
        neg_k=256,          # 여기만 조절
        device=device,
        rank=rank,
        world_size=world_size,
        save_dir=args.save_dir
    )


if __name__ == "__main__":
    main()
