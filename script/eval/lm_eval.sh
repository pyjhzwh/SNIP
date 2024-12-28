#!/bin/sh

export HF_HOME=/data6/panyj/dataset/llm/hf_cache
accelerate launch -m lm_eval --model hf \
    --model_args pretrained=/data6/panyj/llm_output/tinyllama_50k/bf16/checkpoint-55000 \
    --tasks hellaswag,openbookqa,winogrande,arc_challenge,arc_easy,boolq,piqa \
    --batch_size auto \
    --device cuda \
    --output_path /data6/panyj/llm_output/eval/tinyllama_55k_bf16 \
    --use_cache /data6/panyj/llm_output/eval/tinyllama_55k_bf16 \
    --trust_remote_code \
    # --model_args pretrained=/data6/panyj/dataset/llm/models/tinyLlama/TinyLlama-1.1B-step-50K-105b \
    # /data6/panyj/llm_output/tinyllama_50k/bf16

