#!/bin/sh

export CUBLAS_WORKSPACE_CONFIG=:4096:8  # for deterministic
MASTER_PORT=29501

# Parse arguments
efficiency_saving=""
config_file=""
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --config_file) config_file="$2"; shift ;;
        --efficiency_saving) efficiency_saving="$2"; shift ;;
        --fp4_layer_ids) fp4_layer_ids="$2"; shift ;;
        --fp4_layer_types) fp4_layer_types="$2"; shift ;;
        --precision) precision="$2"; shift ;;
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
layer_types=$(jq -c '.layer_types' "$config_file")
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
warmup_steps=$(jq '.warmup_steps' "$config_file")
learning_rate=$(jq '.learning_rate' "$config_file")
global_batch_size=$(jq '.global_batch_size' "$config_file")
gradient_accumulation_steps=$((global_batch_size / (per_device_train_batch_size * num_ranks)))
additional_bf16_fwd_every_n_steps=$(jq '.additional_bf16_fwd_every_n_steps' "$config_file")
save_steps=$(jq '.save_steps' "$config_file")
gradient_checkpointing=$(jq '.gradient_checkpointing' "$config_file")
resume_from_checkpoint_wo_optimizer=$(jq -r '.resume_from_checkpoint_wo_optimizer // empty' "$config_file")
config_name=$(jq -r '.config_name' "$config_file")
tokenizer_name=$(jq -r '.tokenizer_name' "$config_file")

# Set environment variables
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((num_ranks - 1)))
export CUBLAS_WORKSPACE_CONFIG=:4096:8  # for deterministic runs
export WANDB_PROJECT="$wandb_project"
# export WANDB_RUN_ID=6q1vtdm7
# export WANDB_RESUME="allow"

# Check if efficiency_saving is provided
if [[ -n "$precision" ]]; then
    run_name=${precision} #"bf16"
    output_dir="${meta_parent_dir_path}/../${run_name}"

    # Define the command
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
            "--config_file=/home/panyj/llm/QuantFramework/script/deepspeed_config.yaml"
        )
    fi
    cmd+=("run_clm.py"
        "--model_name_or_path=${model_name_or_path}"
        # "--config_name=${config_name}"
        # "--tokenizer_name=${tokenizer_name}"
    )
    if [[ -n "$resume_from_checkpoint" ]]; then
        cmd+=("--resume_from_checkpoint=${resume_from_checkpoint}")
    fi
    if [[ -n "$resume_from_checkpoint_wo_optimizer" ]]; then
        cmd+=("--resume_from_checkpoint_wo_optimizer=${resume_from_checkpoint_wo_optimizer}")
    fi
    cmd+=(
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
        "--warmup_steps=${warmup_steps}"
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
        "--save_steps=${save_steps}"
        "--debug=underflow_overflow"
        "--run_name=${run_name}"
        "--report_to=wandb"
        "--enable_additional_bf16_fwd=True"
        "--additional_bf16_fwd_every_n_steps=${additional_bf16_fwd_every_n_steps}"
        "--gradient_checkpointing=${gradient_checkpointing}"
    )
    if [[ ${precision} == "fp8" ]]; then
        cmd+=(
            "--fpx=True"
            "--fp8_layer=all"
        )
    elif [[ ${precision} == "fp4" ]]; then
        cmd+=(
            "--fpx=True"
            "--fp4_layer=all"
        )
    fi

    # Run the command
    echo "Running training for ${run_name}..."
    "${cmd[@]}"

elif [[ -n "$efficiency_saving" ]]; then
    # Run fpx experiments for the given efficiency_saving
    exp_names=("best") #"best_quant_err" "best_rel_quant_err")
    # exp_names=("best" "best_div_10" "best_quant_err" "best_rel_quant_err")
    # for i in $(seq 0 $((num_random - 1))); do
    #     exp_names+=("random_${i}")
    # done

    for name in "${exp_names[@]}"; do
        output_dir="${meta_parent_dir_path}/../fpx_${efficiency_saving}_${name}"

        # Define the command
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
                "--config_file=/home/panyj/llm/QuantFramework/script/deepspeed_config.yaml"
            )
        fi
        cmd+=("run_clm.py"
            "--model_name_or_path=${model_name_or_path}"
            # "--config_name=${config_name}"
            # "--tokenizer_name=${tokenizer_name}"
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
            "--warmup_steps=${warmup_steps}"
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
            "--save_steps=${save_steps}"
            "--debug=underflow_overflow"
            "--run_name=${efficiency_saving}_${name}"
            "--report_to=wandb"
            "--fpx=True"
            "--fpx_config_file=${meta_parent_dir_path}/fpx_configs/efficiency_saving/${efficiency_saving}/${name}.pt"
            "--enable_additional_bf16_fwd=True"
            "--additional_bf16_fwd_every_n_steps=${additional_bf16_fwd_every_n_steps}"
        )

        # Run the command
        echo "Running training for ${efficiency_saving}_${name}..."
        "${cmd[@]}"
    done
elif [[ -n "$fp4_layer_ids" ]]; then
    output_dir="${meta_parent_dir_path}/../layer_ids_${fp4_layer_ids}"
    # Define the command
    cmd=(
        "/data3/panyj/anaconda3/envs/llm_venv/bin/torchrun"
        "--nproc_per_node=${num_ranks}"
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
        "--save_steps=${save_steps}"
        "--debug=underflow_overflow"
        "--run_name=layer_ids_${fp4_layer_ids}"
        "--report_to=wandb"
        "--fpx=True"
        "--fpx_config_file=${meta_parent_dir_path}/fpx_configs/empirical/layer_ids_${fp4_layer_ids}.pt"
        "--enable_additional_bf16_fwd=True"
        "--additional_bf16_fwd_every_n_steps=${additional_bf16_fwd_every_n_steps}"
    )

    # Run the command
    echo "Running training for layer_ids_${layer_ids}..."
    "${cmd[@]}"

elif [[ -n "$fp4_layer_types" ]]; then
    output_dir="${meta_parent_dir_path}/../layer_types_${fp4_layer_types}"
    cmd=(
        "/data3/panyj/anaconda3/envs/llm_venv/bin/torchrun"
        "--nproc_per_node=${num_ranks}"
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
        "--save_steps=${save_steps}"
        "--debug=underflow_overflow"
        "--run_name=layer_types_${fp4_layer_types}"
        "--report_to=wandb"
        "--fpx=True"
        "--fpx_config_file=${meta_parent_dir_path}/fpx_configs/empirical/layer_types_${fp4_layer_types}.pt"
        "--enable_additional_bf16_fwd=True"
        "--additional_bf16_fwd_every_n_steps=${additional_bf16_fwd_every_n_steps}"
    )

    # Run the command
    echo "Running training for layer_types_${fp4_layer_types}..."
    "${cmd[@]}"
fi
