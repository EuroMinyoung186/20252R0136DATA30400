#!/bin/bash

export KEYWORD_PATH=./Amazon_products/class_related_keywords.txt
export CLASS_PATH=./Amazon_products/classes.txt
export TRAIN_DOCUMENT_PATH=./Amazon_products/train/train_corpus.txt
export TRAIN_OUTPUT_PATH=./data_preprocessing/data/bm25_score_train.json
export OUTDIR=./data_preprocessing/data
export FINAL_PATH=combined_all_train.jsonl
export CONCAT_FINAL_PATH=./data_preprocessing/data/combined_all_train.jsonl
export FILTERED_PATH=./data_preprocessing/data/final_filter.jsonl
export BASELINE_PATH=./data_preprocessing/data/class_baseline_median.json
export GATE_PATH=./data_preprocessing/data/class_gate_conf_top5_q70.json
export SAVE_PATH=./data_preprocessing/data/class_bert_embeddings_no_keywords.pt
export N_PROCESS=7

#python ./data_preprocessing/bm25.py \
#  --keyword_path $KEYWORD_PATH \
#  --class_path $CLASS_PATH \
#  --train_document_path $TRAIN_DOCUMENT_PATH \
#  --train_output_path $TRAIN_OUTPUT_PATH \
#  --n_process $N_PROCESS

#python ./data_preprocessing/combined.py \
#  --corpus_txt_path $TRAIN_DOCUMENT_PATH \
#  --class_path $CLASS_PATH \
#  --tfidf_score_path $TRAIN_OUTPUT_PATH \
#  --out_dir $OUTDIR \
#  --n_process $N_PROCESS

#python ./data_preprocessing/merge.py \
#  --out_dir $OUTDIR \
#  --final_path $FINAL_PATH \
#  --n_process $N_PROCESS

python ./data_preprocessing/confidence_filter.py \
  --input_path $CONCAT_FINAL_PATH \
  --output_path $FILTERED_PATH \
  --baseline_path $BASELINE_PATH \
  --gate_path $GATE_PATH

python ./data_preprocessing/bert_process.py \
  --class_txt_path $CLASS_PATH \
  --save_path $SAVE_PATH

