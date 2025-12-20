export CLASS_PATH=./Amazon_products/classes.txt
export HIERARCHY_PATH=./Amazon_products/class_hierarchy.txt
export BERT_PATH=./data_preprocessing/data/class_bert_embeddings_no_keywords.pt
export CORE_JSONL_PATH=./data_preprocessing/data/final_filter.jsonl
export SAVE_DIR=./checkpoints
export N_GPU=2

torchrun --nproc_per_node=$N_GPU ./src/train_taxoclass_filter.py \
  --hierarchy_path $HIERARCHY_PATH \
  --class_path $CLASS_PATH \
  --bert_emb_path $BERT_PATH \
  --core_jsonl_path $CORE_JSONL_PATH \
  --save_dir $SAVE_DIR