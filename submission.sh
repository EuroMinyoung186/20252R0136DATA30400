export BASE_DIR=./Amazon_products/
export CHEK_DIR=./checkpoints
export BERT_PATH=./data_preprocessing/data/class_bert_embeddings_no_keywords.pt
export epoch=20

python ./src/test.py \
  --base_dir $BASE_DIR \
  --chek_dir $CHEK_DIR \
  --bert_emb_path $BERT_PATH \
  --epoch $epoch