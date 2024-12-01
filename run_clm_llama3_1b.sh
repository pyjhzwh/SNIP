#!/bin/sh

export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8  # for deterministic
export WANDB_PROJECT=llama3_1b
# # https://github.com/huggingface/transformers/issues/25032 resume wandb
export WANDB_RESUME="allow"
# export WANDB_RUN_ID=9vgjru5m
# export WANDB_DISABLED=True

LOSS_BUDGET=0.1
# for layer_id in {0..15};
# do
# for layer_type in "self_attn.q_proj" "self_attn.k_proj" "self_attn.v_proj" "self_attn.o_proj" "mlp.gate_proj" "mlp.up_proj" "mlp.down_proj";
# do
# layer_name=${layer_id}.${layer_type}
# RUN_NAME=fp8_${layer_name}
# layer_name=all
# RUN_NAME=llama3_1b_1k_fp4_e2m1_rowwise_${layer_name}
for name in "best" "random_0" "random_1" "random_2" "random_3" "random_4";
do
RUN_NAME=fpx_${LOSS_BUDGET}_${name}
# rm -r /data3/panyj/llm_output/${RUN_NAME}
numactl -a -N 0 -m 0 /data3/panyj/anaconda3/envs/llm_venv/bin/torchrun --nproc_per_node 1 run_clm.py \
    --model_name_or_path /data3/panyj/dataset/llm/models/Llama-3.2-1B \
    --resume_from_checkpoint /data3/panyj/llm_output/llama3_1b_fpx_bf16/checkpoint-1000 \
    --output_dir /data3/panyj/llm_output/llama3_1b_1k/${RUN_NAME} \
    --dataset_name /data3/panyj/dataset/llm/openwebtext \
    --cache_dir /data3/panyj/dataset/llm \
    --grouped_dataset_name /data3/panyj/dataset/llm/openwebtext/grouped \
    --preprocessing_num_workers 32 \
    --do_train \
    --do_eval \
    --dataloader_num_workers 8 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --bf16 \
    --bf16_full_eval \
    --lr_scheduler_type "constant" \
    --learning_rate 1e-6 \
    --weight_decay 1e-1 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --max_grad_norm 1.0 \
    --trust_remote_code=True \
    --max_steps 1500 \
    --logging_steps 1 \
    --max_eval_samples 1000 \
    --save_steps 1000 \
    --debug underflow_overflow \
    --run_name ${RUN_NAME} \
    --fpx True \
    --fpx_config_file /data3/panyj/llm_output/llama3_1b_1k/llama3_1b_1k_est_err/fpx_configs/${LOSS_BUDGET}/${name}.pt \
    # --fp4_layer ${layer_name} \
    # --model_name_or_path /data3/panyj/dataset/llm/models/Llama-3.2-1B \
    # --report_to wandb \
    # --warmup_steps 2000 \
    # --fpx_config_file /data3/panyj/llm_output/gpt2_estimate_quant_error/fpx_configs/${LOSS_BUDGET}/${name}.pt \
    # --gradient_accumulation_steps 5 * 8 \
    # --lr_scheduler_kwargs '{"num_warmup_steps": 2000, "min_lr_rate": 0.1}' \
    # --torch_compile True \
# rm -r /data3/panyj/llm_output/llama3_1b_1k/${RUN_NAME}/checkpoint-1
done
# done