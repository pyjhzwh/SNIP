#!/bin/sh

export CUDA_VISIBLE_DEVICES=0,1
export CUBLAS_WORKSPACE_CONFIG=:4096:8  # for deterministic
export WANDB_PROJECT=gpt2_fpx
# # https://github.com/huggingface/transformers/issues/25032 resume wandb
export WANDB_RESUME="allow"
# export WANDB_RUN_ID=oeiqx6ma
export WANDB_DISABLED=True

# LOSS_BUDGET=0.05
# for name in "best" "random_0" "random_1" "random_2" "random_3" "random_4";
# do
# RUN_NAME=gpt2_${LOSS_BUDGET}_${name}

for layer_id in {0..11};
do
for layer_type in "attn.c_attn" "attn.c_proj" "mlp.c_fc" "mlp.c_proj";
do
layer_name=${layer_id}.${layer_type}
# layer_name=2.attn.c_attn
echo fp8 ${layer_name}
RUN_NAME=gpt2_fp8_${layer_name}
rm -r /data3/panyj/llm_output/${RUN_NAME}

numactl -a -N 0 -m 0 /data3/panyj/anaconda3/envs/llm_venv/bin/torchrun --nproc_per_node 2 ../run_clm.py \
    --output_dir /data3/panyj/llm_output/${RUN_NAME} \
    --model_name_or_path /data3/panyj/dataset/llm/models/gpt2 \
    --dataset_name /data3/panyj/dataset/llm/openwebtext \
    --cache_dir /data3/panyj/dataset/llm \
    --grouped_dataset_name /data3/panyj/dataset/llm/openwebtext/grouped \
    --preprocessing_num_workers 32 \
    --do_train \
    --do_eval \
    --dataloader_num_workers 8 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --bf16 \
    --bf16_full_eval \
    --lr_scheduler_type "constant" \
    --learning_rate 1e-6 \
    --weight_decay 1e-1 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --max_grad_norm 1.0 \
    --trust_remote_code=True \
    --max_steps 1 \
    --logging_steps 1 \
    --max_eval_samples 1000 \
    --save_steps 1000 \
    --debug underflow_overflow \
    --run_name ${RUN_NAME} \
    --fpx True \
    --fp8_layer ${layer_name} \
    # --report_to wandb \

    # --warmup_steps 2000 \
    # --fpx_config_file /data3/panyj/llm_output/gpt2_estimate_quant_error/fpx_configs/${LOSS_BUDGET}/${name}.pt \
    # --gradient_accumulation_steps 5 * 8 \
    # --lr_scheduler_kwargs '{"num_warmup_steps": 2000, "min_lr_rate": 0.1}' \
    # --torch_compile True \

done
done