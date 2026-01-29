#!/bin/bash

MODE="full"       # demo, full
NOTE="_"
DATASET_FILE="../LongBench-Cite-${MODE}.json"
MODEL_PATH="/data/LLM/LongCite-llama3.1-8b"
RAW_RESULT_FILE="./output/run_${MODE}_${NOTE}_$(basename "$MODEL_PATH").jsonl"
PREFIX_TAIL_FILE="./prefix_output/prefix_${MODE}_qwen-max.jsonl"

FORMAT_RESULT_FILE="./longbench_output/$(basename "${RAW_RESULT_FILE%.jsonl}").json"

echo "Dataset: ${MODE}"
echo "Note: ${NOTE}"
echo "MODEL: ${MODEL_PATH}"


echo "Step 1: run run_with_kv_cache.py"
CUDA_VISIBLE_DEVICES=0,1,2,3 python run_with_kv_cache.py \
    --input "$DATASET_FILE" \
    --output "$RAW_RESULT_FILE" \
    --model "$MODEL_PATH" \
    --prefix-tail-file "$PREFIX_TAIL_FILE" \
    --max-tokens 1024 \
    --context-char-limit 128000
    # --debug \
    # --overwrite

# exit 1

if [ $? -ne 0 ]; then
    echo "Error!"
    exit 1
fi

cd ..
cd LongBench-Cite

echo "Step 3: evaluation"
python eval_cite.py --pred_path "./src/${FORMAT_RESULT_FILE}"
python eval_correct.py --pred_path "./src/${FORMAT_RESULT_FILE}"

echo "All done!"