import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--out_dir", type=str)
parser.add_argument("--final_path", type=str)
parser.add_argument("--n_process", type=int)

args = parser.parse_args()

out_dir = args.out_dir
final_path = os.path.join(out_dir, args.final_path)
NUM_WORKERS = args.n_process


with open(final_path, "w") as fout:
    for worker_id in range(NUM_WORKERS):
        worker_path = os.path.join(out_dir, f"combined_worker_{worker_id}.jsonl")

        if not os.path.exists(worker_path):
            print(f"[WARN] missing: {worker_path}")
            continue

        with open(worker_path, "r") as fin:
            for line in fin:
                if line.strip():
                    fout.write(line)

print("✅ Combined merge done:")
print(" -", final_path)
