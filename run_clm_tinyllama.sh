#!/bin/sh

export CUDA_VISIBLE_DEVICES=0
export WORD_SIZE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8  # for deterministic
export WANDB_PROJECT=tinyllama
# # https://github.com/huggingface/transformers/issues/25032 resume wandb
export WANDB_RESUME="allow"
# export WANDB_RUN_ID=uktbzxx
# export WANDB_DISABLED=True
MASTER_PORT=29502

# LOSS_BUDGET=0.03
# for layer_id in {2..14};
# do
# for layer_type in "self_attn.q_proj" "self_attn.k_proj" "self_attn.v_proj" "self_attn.o_proj" "mlp.gate_proj" "mlp.up_proj" "mlp.down_proj";
# do
# layer_name=${layer_id}.${layer_type}
# layer_name="1.mlp.down_proj"
# RUN_NAME=fp8_${layer_name}_test
# for name in "best" "random_0" "random_1" "random_2" "random_3" "random_4";
# do
# RUN_NAME=fpx_${LOSS_BUDGET}_${name}_additional_bf16
RUN_NAME=bf16
rm -r /data3/panyj/llm_output/tinyllama/${RUN_NAME}
numactl -a -N 0 -m 0 /data3/panyj/anaconda3/envs/llm_venv/bin/torchrun \
    --nproc_per_node 1 --master_port ${MASTER_PORT} \
    run_clm.py \
    --model_name_or_path /data6/panyj/dataset/llm/models/tinyLlama/TinyLlama-1.1B-step-50K-105b \
    --resume_from_checkpoint /data6/panyj/dataset/llm/models/tinyLlama/TinyLlama-1.1B-step-50K-105b \
    --output_dir /data6/panyj/llm_output/tinyllama/${RUN_NAME} \
    --dataset_name /data6/panyj/dataset/llm/slim_star \
    --cache_dir /data6/panyj/dataset/llm \
    --grouped_dataset_name /data6/panyj/dataset/llm/slim_star \
    --block_size 2048 \
    --preprocessing_num_workers 32 \
    --do_train \
    --do_eval \
    --dataloader_num_workers 8 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 8 \
    --bf16 \
    --bf16_full_eval \
    --lr_scheduler_type "constant" \
    --learning_rate 4e-5 \
    --weight_decay 1e-1 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --gradient_accumulation_steps 1 \
    --max_grad_norm 1.0 \
    --trust_remote_code True \
    --max_steps 50001 \
    --logging_steps 1 \
    --max_eval_samples 1000 \
    --save_steps 1000 \
    --debug underflow_overflow \
    --run_name ${RUN_NAME} \
    --report_to none \
    # --fpx True \
    # --fpx_config_file /data3/panyj/llm_output/llama3_1b_est_err_1k/fpx_configs/efficiency_saving/0.65/best.pt \
    # --fpx_config_file /data3/panyj/llm_output/llama3_1b_1k/llama3_1b_1k_est_err/fpx_configs/${LOSS_BUDGET}/${name}.pt \
    # --fp8_layer ${layer_name} \
    # --fp4_layer ${layer_name} \
    # --model_name_or_path /data3/panyj/dataset/llm/models/Llama-3.2-1B \
    # --report_to wandb \
    # --warmup_steps 2000 \
    # --gradient_accumulation_steps 5 * 8 \
    # --lr_scheduler_kwargs '{"num_warmup_steps": 2000, "min_lr_rate": 0.1}' \
    # --torch_compile True \
# rm -r /data3/panyj/llm_output/llama3_1b_1k_fp8_layers_1001/${RUN_NAME}/checkpoint-1001
# done
# done