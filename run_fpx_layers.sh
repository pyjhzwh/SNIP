#!/bin/sh

export CUBLAS_WORKSPACE_CONFIG=:4096:8  # for deterministic
MASTER_PORT=29501

# Parse arguments
efficiency_saving=""
config_file=""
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
meta_parent_dir_path=$(jq -r '.meta_parent_dir_path' "$config_file")
num_ranks=$(jq '.num_ranks' "$config_file")
add_noise_num=$(jq '.add_noise_num' "$config_file")
save_grad_dir_parent=$(jq -r '.save_grad_dir' "$config_file")
num_layers=$(jq '.num_layers' "$config_file")
layer_types=$(jq -r '.layer_types[]' "$config_file")
model_name_or_path=$(jq -r '.model_name_or_path' "$config_file")
resume_from_checkpoint=$(jq -r '.resume_from_checkpoint // empty' "$config_file")
dataset_name=$(jq -r '.dataset_name' "$config_file")
cache_dir=$(jq -r '.cache_dir' "$config_file")
grouped_dataset_name=$(jq -r '.grouped_dataset_name' "$config_file")
train_max_step=$(jq '.train_max_step' "$config_file")
num_random=$(jq '.num_random' "$config_file")
wandb_project=$(jq -r '.wandb_project' "$config_file")
per_device_train_batch_size=$(jq '.per_device_train_batch_size' "$config_file")
per_device_eval_batch_size=$(jq '.per_device_eval_batch_size' "$config_file")
lr_scheduler_type=$(jq -r '.lr_scheduler_type' "$config_file")
learning_rate=$(jq '.learning_rate' "$config_file")
global_batch_size=$(jq '.global_batch_size' "$config_file")
gradient_accumulation_steps=$((global_batch_size / (per_device_train_batch_size * num_ranks)))
additional_bf16_fwd_every_n_steps=$(jq '.additional_bf16_fwd_every_n_steps' "$config_file")
save_steps=$(jq '.save_steps' "$config_file")
gradient_checkpointing=$(jq '.gradient_checkpointing' "$config_file")
resume_from_checkpoint_wo_optimizer=$(jq -r '.resume_from_checkpoint_wo_optimizer // empty' "$config_file")

gradient_accumulation_steps=1

# Set environment variables
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((num_ranks - 1)))
export CUBLAS_WORKSPACE_CONFIG=:4096:8  # for deterministic runs
# export WANDB_PROJECT="$wandb_project"
# # export WANDB_RUN_ID=apiqytr9
# export WANDB_RESUME="allow"

name="bf16"
output_dir="${meta_parent_dir_path}/../debug/${name}"
model_name_or_path="/home/panyj/turbo_data/llm_output/openllama/openllama_100k/bf16/checkpoint-100500"
resume_from_checkpoint="/home/panyj/turbo_data/llm_output/openllama/openllama_100k/bf16/checkpoint-100500"
train_max_step=100501

# Define the command
if [ "$use_accelerate" = false ]; then
    cmd=(
        "torchrun"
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
cmd+=("run_clm.py"
    "--model_name_or_path=${model_name_or_path}"
)
if [[ -n "$resume_from_checkpoint" ]]; then
    cmd+=("--resume_from_checkpoint=${resume_from_checkpoint}")
fi
if [[ -n "$resume_from_checkpoint_wo_optimizer" ]]; then
    cmd+=("--resume_from_checkpoint_wo_optimizer=${resume_from_checkpoint_wo_optimizer}")
fi
cmd+=(
    # "/data3/panyj/anaconda3/envs/llm_venv/bin/torchrun"
    # "--nproc_per_node=${num_ranks}"
    # "run_clm.py"
    # "--model_name_or_path=${model_name_or_path}"
    # "--resume_from_checkpoint=${resume_from_checkpoint}"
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
    "--lr_scheduler_type=${lr_scheduler_type}"
    "--learning_rate=${learning_rate}"
    "--gradient_accumulation_steps=${gradient_accumulation_steps}"
    "--weight_decay=1e-1"
    "--adam_beta1=0.9"
    "--adam_beta2=0.95"
    "--max_grad_norm=1.0"
    "--trust_remote_code=True"
    "--max_steps=${train_max_step}"
    "--logging_steps=1"
    "--max_eval_samples=1000"
    "--save_strategy=no"
    "--debug=underflow_overflow"
    "--report_to=none"
)
# Run the command
echo "Running training for ${name}..."
"${cmd[@]}"

for layer_id in $(seq 21 $((num_layers - 1))); do
    for layer_type in ${layer_types}; do
        name="${layer_id}.${layer_type}"
        # output_dir="${meta_parent_dir_path}/../fpx_${efficiency_saving}_${name}"
        # model_name_or_path="/home/panyj/turbo_data/llm_output/openllama/openllama_100k/fpx_${efficiency_saving}_${name}"
        # resume_from_checkpoint="/home/panyj/turbo_data/llm_output/openllama/openllama_100k/fpx_${efficiency_saving}_${name}/checkpoint-101000"
        output_dir="${meta_parent_dir_path}/../debug/fp4_${name}"
        model_name_or_path="/home/panyj/turbo_data/llm_output/openllama/openllama_100k/bf16/checkpoint-100500"
        resume_from_checkpoint="/home/panyj/turbo_data/llm_output/openllama/openllama_100k/bf16/checkpoint-100500"
        train_max_step=100501

        # Define the command
        if [ "$use_accelerate" = false ]; then
            cmd=(
                "torchrun"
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
        cmd+=("run_clm.py"
            "--model_name_or_path=${model_name_or_path}"
        )
        if [[ -n "$resume_from_checkpoint" ]]; then
            cmd+=("--resume_from_checkpoint=${resume_from_checkpoint}")
        fi
        if [[ -n "$resume_from_checkpoint_wo_optimizer" ]]; then
            cmd+=("--resume_from_checkpoint_wo_optimizer=${resume_from_checkpoint_wo_optimizer}")
        fi
        cmd+=(
            # "/data3/panyj/anaconda3/envs/llm_venv/bin/torchrun"
            # "--nproc_per_node=${num_ranks}"
            # "run_clm.py"
            # "--model_name_or_path=${model_name_or_path}"
            # "--resume_from_checkpoint=${resume_from_checkpoint}"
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
            "--lr_scheduler_type=${lr_scheduler_type}"
            "--learning_rate=${learning_rate}"
            "--gradient_accumulation_steps=${gradient_accumulation_steps}"
            "--weight_decay=1e-1"
            "--adam_beta1=0.9"
            "--adam_beta2=0.95"
            "--max_grad_norm=1.0"
            "--trust_remote_code=True"
            "--max_steps=${train_max_step}"
            "--logging_steps=1"
            "--max_eval_samples=1000"
            "--save_strategy=no"
            # "--save_steps=${save_steps}"
            "--debug=underflow_overflow"
            "--report_to=none"
            "--fpx=True"
            "--fp4_layer=${name}"
            # "--fpx_config_file=${meta_parent_dir_path}/fpx_configs/efficiency_saving/${efficiency_saving}/${name}.pt"
        )

        # Run the command
        echo "Running training for ${name}..."
        "${cmd[@]}"
        # rm checkpoint-100501
        # rm -r "${output_dir}/checkpoint-100501"
    done
done