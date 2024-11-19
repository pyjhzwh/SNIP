#!/bin/bash

python run_clm.py \
    --model_name_or_path /nfs/turbo/coe-mahlke/llm/ckpt/gpt2-124m/gpt \
    --dataset_name /nfs/turbo/coe-mahlke/wikitext \
    --dataset_config_name wikitext-2-raw-v1 \
    --cache_dir /nfs/turbo/coe-mahlke/llm/ \
    --output_dir /scratch/mahlke_root/mahlke0/panyj/ \
    --streaming \
    --do_eval \
    --dataloader_num_workers 64 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --bf16 \