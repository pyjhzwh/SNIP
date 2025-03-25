#!/bin/sh

MASTER_PORT=29503

# Parse arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --config_file) config_file="$2"; shift ;;
        --use_accelerate) use_accelerate=true ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

if [[ -z "$config_file" ]]; then
    echo "Error: --config_file is required."
    exit 1
fi

use_accelerate="${use_accelerate:-false}"

# Load configuration from JSON
output_dir=$(jq -r '.meta_parent_dir_path' "$config_file")
num_ranks=$(jq '.num_ranks' "$config_file")
add_noise_num=$(jq '.add_noise_num' "$config_file")
save_grad_dir_parent=$(jq -r '.save_grad_dir' "$config_file")
num_layers=$(jq '.num_layers' "$config_file")
layer_types=$(jq -c '.layer_types' "$config_file" | jq -r '.[-1]')

model_name_or_path=$(jq -r '.model_name_or_path' "$config_file")
resume_from_checkpoint=$(jq -r '.resume_from_checkpoint' "$config_file")
dataset_name=$(jq -r '.dataset_name' "$config_file")
cache_dir=$(jq -r '.cache_dir' "$config_file")
grouped_dataset_name=$(jq -r '.grouped_dataset_name' "$config_file")
collect_stats_max_steps=$(jq '.collect_stats_max_steps' "$config_file")
per_device_train_batch_size=$(jq '.per_device_train_batch_size' "$config_file")
per_device_eval_batch_size=$(jq '.per_device_eval_batch_size' "$config_file")
learning_rate=$(jq '.learning_rate' "$config_file")
# we just use gradient_accumulation_steps=1, regardless of the value in the config
# since this is just to collect stats, not to train the model
gradient_checkpointing=$(jq '.gradient_checkpointing' "$config_file")
resume_from_checkpoint_wo_optimizer=$(jq -r '.resume_from_checkpoint_wo_optimizer // empty' "$config_file")
save_steps=$(jq '.save_steps' "$config_file")

# Set environment variables
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((num_ranks - 1)))
export CUBLAS_WORKSPACE_CONFIG=":4096:8"  # for deterministic runs

# 1. Get the basic metadata for estimating the proxy quality metric
if [ "$use_accelerate" = false ]; then
    cmd=(
        "torchrun"
        "--master_port=${MASTER_PORT}"
        "--nproc_per_node=${num_ranks}"
    )
else
    cmd=(
        "accelerate"
        "launch"
        "--main_process_port=${MASTER_PORT}"
        "--config_file=/home/panyj/llm/QuantFramework/script/deepspeed_config_collect_stats.yaml"
    )
fi
cmd+=(
    # "/data3/panyj/anaconda3/envs/llm_venv/bin/torchrun"
    # "--nproc_per_node=${num_ranks}"
    "run_clm.py"
    "--model_name_or_path=${model_name_or_path}"
    "--resume_from_checkpoint=${resume_from_checkpoint}"
    "--output_dir=${output_dir}"
    "--dataset_name=${dataset_name}"
    "--cache_dir=${cache_dir}"
    "--grouped_dataset_name=${grouped_dataset_name}"
    "--preprocessing_num_workers=32"
    "--do_train"
    "--dataloader_num_workers=8"
    "--per_device_train_batch_size=${per_device_train_batch_size}"
    "--per_device_eval_batch_size=${per_device_eval_batch_size}"
    "--bf16"
    "--bf16_full_eval"
    "--lr_scheduler_type=constant"
    "--learning_rate=${learning_rate}"
    "--optim=adamw_collect_stats"
    "--weight_decay=1e-1"
    "--adam_beta1=0.9"
    "--adam_beta2=0.95"
    "--max_grad_norm=1.0"
    "--trust_remote_code=True"
    "--max_steps=${collect_stats_max_steps}"
    "--logging_steps=1"
    "--max_eval_samples=1000"
    "--save_steps=${save_steps}"
    "--debug=underflow_overflow"
    "--estimate_quant_error=True"
    "--collect_optimizer_stats=True"
    "--report_to=none"
)

echo "Running command for basic metadata..."
"${cmd[@]}"

# # Compute the last layer name
# last_layer_name=$((num_layers - 1)).${layer_types}

# # 2. Add noise to the last layer in the backward pass
# export SAVE_GRAD_DIR="${save_grad_dir_parent}/bwd_${last_layer_name}"
# mkdir -p "$SAVE_GRAD_DIR"

# output_tmp="${output_dir}/../tmp"
# for add_noise in $(seq 0 $add_noise_num); do
#     if [ "$use_accelerate" = false ]; then
#         cmd=(
#             "torchrun"
#             "--master_port=${MASTER_PORT}"
#             "--nproc_per_node=${num_ranks}"
#         )
#     else
#         cmd=(
#             "accelerate"
#             "launch"
#             "--main_process_port=${MASTER_PORT}"
#             "--config_file=/home/panyj/llm/QuantFramework/script/deepspeed_config_collect_stats.yaml"
#         )
#     fi
#     cmd+=(
#         # "/data3/panyj/anaconda3/envs/llm_venv/bin/torchrun"
#         # "--nproc_per_node=${num_ranks}"
#         "run_clm.py"
#         "--model_name_or_path=${model_name_or_path}"
#         "--resume_from_checkpoint=${resume_from_checkpoint}"
#         "--output_dir=${output_tmp}"
#         "--dataset_name=${dataset_name}"
#         "--cache_dir=${cache_dir}"
#         "--grouped_dataset_name=${grouped_dataset_name}"
#         "--preprocessing_num_workers=32"
#         "--do_train"
#         "--dataloader_num_workers=8"
#         "--per_device_train_batch_size=${per_device_train_batch_size}"
#         "--per_device_eval_batch_size=${per_device_eval_batch_size}"
#         "--bf16"
#         "--bf16_full_eval"
#         "--lr_scheduler_type=constant"
#         "--learning_rate=0"
#         "--weight_decay=1e-1"
#         "--adam_beta1=0.9"
#         "--adam_beta2=0.95"
#         "--max_grad_norm=1.0"
#         "--trust_remote_code=True"
#         "--max_steps=${collect_stats_max_steps}"
#         "--logging_steps=1"
#         "--max_eval_samples=1000"
#         "--save_steps=${save_steps}"
#         "--debug=underflow_overflow"
#         "--estimate_quant_error=True"
#         "--add_noise=${add_noise}"
#         "--add_noise_bwd_layer_name=${last_layer_name}"
#         "--save_grad=True"
#         "--report_to=none"
#     )
#     echo "Running command for add_noise=${add_noise}..."
#     "${cmd[@]}"
#     rm -rf "$output_tmp"
# done

# # 3. Add noise to the last layer in the forward pass
# export SAVE_GRAD_DIR="${save_grad_dir_parent}/fwd_${last_layer_name}"
# mkdir -p "$SAVE_GRAD_DIR"

# for add_noise in $(seq 0 $add_noise_num); do
#     if [ "$use_accelerate" = false ]; then
#         cmd=(
#             "torchrun"
#             "--master_port=${MASTER_PORT}"
#             "--nproc_per_node=${num_ranks}"
#         )
#     else
#         cmd=(
#             "accelerate"
#             "launch"
#             "--main_process_port=${MASTER_PORT}"
#             "--config_file=/home/panyj/llm/QuantFramework/script/deepspeed_config_collect_stats.yaml"
#         )
#     fi
#     cmd+=(
#         # "/data3/panyj/anaconda3/envs/llm_venv/bin/torchrun"
#         # "--nproc_per_node=${num_ranks}"
#         "run_clm.py"
#         "--model_name_or_path=${model_name_or_path}"
#         "--resume_from_checkpoint=${resume_from_checkpoint}"
#         "--output_dir=${output_tmp}"
#         "--dataset_name=${dataset_name}"
#         "--cache_dir=${cache_dir}"
#         "--grouped_dataset_name=${grouped_dataset_name}"
#         "--preprocessing_num_workers=32"
#         "--do_train"
#         "--dataloader_num_workers=8"
#         "--per_device_train_batch_size=${per_device_train_batch_size}"
#         "--per_device_eval_batch_size=${per_device_eval_batch_size}"
#         "--bf16"
#         "--bf16_full_eval"
#         "--lr_scheduler_type=constant"
#         "--learning_rate=0"
#         "--weight_decay=1e-1"
#         "--adam_beta1=0.9"
#         "--adam_beta2=0.95"
#         "--max_grad_norm=1.0"
#         "--trust_remote_code=True"
#         "--max_steps=${collect_stats_max_steps}"
#         "--logging_steps=1"
#         "--max_eval_samples=1000"
#         "--save_steps=${save_steps}"
#         "--debug=underflow_overflow"
#         "--estimate_quant_error=True"
#         "--add_noise=${add_noise}"
#         "--add_noise_fwd_layer_name=${last_layer_name}"
#         "--save_grad=True"
#         "--report_to=none"
#     )
#     echo "Running command for add_noise=${add_noise}..."
#     "${cmd[@]}"
#     rm -rf "$output_tmp"
# done
