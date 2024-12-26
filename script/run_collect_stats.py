import argparse
import os
import subprocess
import json

if __name__ == "__main__":

    # Create an ArgumentParser object
    parser = argparse.ArgumentParser(description="Generate fpx configs.")

    # Defining arguments
    parser.add_argument(
        "--config_file", type=str, required=True, help="Path to the config json file"
    )

    # Parse the arguments
    args = parser.parse_args()

    # Load configuration from JSON
    with open(args.config_file, "r") as f:
        config = json.load(f)

    output_dir = config["meta_parent_dir_path"]
    num_ranks = config["num_ranks"]
    add_noise_num = config["add_noise_num"]
    save_grad_dir_parent = config["save_grad_dir"]
    num_layers = config["num_layers"]
    layer_types = config["layer_types"]

    model_name_or_path = config["model_name_or_path"]
    resume_from_checkpoint = config["resume_from_checkpoint"]
    dataset_name = config["dataset_name"]
    cache_dir = config["cache_dir"]
    grouped_dataset_name = config["grouped_dataset_name"]

    # Set environment variables
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join([str(i) for i in range(num_ranks)])
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # for deterministic

    ############## 1. Get the basic metadata for estimating the proxy quality metric
    cmd = [
        "/data3/panyj/anaconda3/envs/llm_venv/bin/torchrun",
        f"--nproc_per_node={num_ranks}",
        "run_clm.py",
        f"--model_name_or_path={model_name_or_path}",
        f"--resume_from_checkpoint={resume_from_checkpoint}",
        f"--output_dir={output_dir}",
        f"--dataset_name={dataset_name}",
        f"--cache_dir={cache_dir}",
        f"--grouped_dataset_name={grouped_dataset_name}",
        "--preprocessing_num_workers=32",
        "--do_train",
        "--do_eval",
        "--dataloader_num_workers=8",
        "--per_device_train_batch_size=4",
        "--per_device_eval_batch_size=4",
        "--bf16",
        "--bf16_full_eval",
        "--lr_scheduler_type=constant",
        "--learning_rate=0",
        "--weight_decay=1e-1",
        "--adam_beta1=0.9",
        "--adam_beta2=0.95",
        "--max_grad_norm=1.0",
        "--trust_remote_code=True",
        "--max_steps=1001",
        "--logging_steps=1",
        "--max_eval_samples=1000",
        "--save_steps=1000",
        "--debug=underflow_overflow",
        "--estimate_quant_error=True",
        "--collect_optimizer_stats=True",
        "--report_to=none",
    ]

    print("Running command for basic metadata...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        print(result.stdout)  # Output from the command
        if result.stderr:
            print("Error:", result.stderr)
    except Exception as e:
        print(f"Error running command for basic metadata: {e}")

    # Compute the last layer name
    last_layer_name = f"{num_layers - 1}.{layer_types[-1]}"

    # Set SAVE_GRAD_DIR environment variable
    os.environ["SAVE_GRAD_DIR"] = f"{save_grad_dir_parent}/bwd_{last_layer_name}"
    os.makedirs(os.environ["SAVE_GRAD_DIR"], exist_ok=True)

    #########################  2. Add noise to the last layer in the backward pass
    # Run commands in a loop for each noise value
    output_dir = f"{output_dir}/../tmp"
    for add_noise in range(add_noise_num + 1):
        cmd = [
            "/data3/panyj/anaconda3/envs/llm_venv/bin/torchrun",
            f"--nproc_per_node={num_ranks}",
            "run_clm.py",
            f"--model_name_or_path={model_name_or_path}",
            f"--resume_from_checkpoint={resume_from_checkpoint}",
            f"--output_dir={output_dir}",
            f"--dataset_name={dataset_name}",
            f"--cache_dir={cache_dir}",
            f"--grouped_dataset_name={grouped_dataset_name}",
            "--preprocessing_num_workers=32",
            "--do_train",
            "--do_eval",
            "--dataloader_num_workers=8",
            "--per_device_train_batch_size=4",
            "--per_device_eval_batch_size=4",
            "--bf16",
            "--bf16_full_eval",
            "--lr_scheduler_type=constant",
            "--learning_rate=0",
            "--weight_decay=1e-1",
            "--adam_beta1=0.9",
            "--adam_beta2=0.95",
            "--max_grad_norm=1.0",
            "--trust_remote_code=True",
            "--max_steps=1001",
            "--logging_steps=1",
            "--max_eval_samples=1000",
            "--save_steps=1000",
            "--debug=underflow_overflow",
            "--estimate_quant_error=True",
            "--collect_optimizer_stats=True",
            f"--add_noise={add_noise}",
            f"--add_noise_bwd_layer_name={last_layer_name}",
            "--save_grad=True",
            "--report_to=none",
        ]
        print(f"Running command for add_noise={add_noise}...")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            print(result.stdout)  # Output from the command
            if result.stderr:
                print(f"Error for add_noise={add_noise}:", result.stderr)
            # rm -rf {output_dir}
            subprocess.run(["rm", "-rf", output_dir])
        except Exception as e:
            print(f"Error running command for add_noise={add_noise}: {e}")

    #########################  3. Add noise to the last layer in the forward pass
    # Run commands in a loop for each noise value
    os.environ["SAVE_GRAD_DIR"] = f"{save_grad_dir_parent}/fwd_{last_layer_name}"
    os.makedirs(os.environ["SAVE_GRAD_DIR"], exist_ok=True)
    output_dir = f"{output_dir}/../tmp"
    for add_noise in range(add_noise_num + 1):
        cmd = [
            "/data3/panyj/anaconda3/envs/llm_venv/bin/torchrun",
            f"--nproc_per_node={num_ranks}",
            "run_clm.py",
            f"--model_name_or_path={model_name_or_path}",
            f"--resume_from_checkpoint={resume_from_checkpoint}",
            f"--output_dir={output_dir}",
            f"--dataset_name={dataset_name}",
            f"--cache_dir={cache_dir}",
            f"--grouped_dataset_name={grouped_dataset_name}",
            "--preprocessing_num_workers=32",
            "--do_train",
            "--do_eval",
            "--dataloader_num_workers=8",
            "--per_device_train_batch_size=4",
            "--per_device_eval_batch_size=4",
            "--bf16",
            "--bf16_full_eval",
            "--lr_scheduler_type=constant",
            "--learning_rate=0",
            "--weight_decay=1e-1",
            "--adam_beta1=0.9",
            "--adam_beta2=0.95",
            "--max_grad_norm=1.0",
            "--trust_remote_code=True",
            "--max_steps=1001",
            "--logging_steps=1",
            "--max_eval_samples=1000",
            "--save_steps=1000",
            "--debug=underflow_overflow",
            "--estimate_quant_error=True",
            "--collect_optimizer_stats=True",
            f"--add_noise={add_noise}",
            f"--add_noise_fwd_layer_name={last_layer_name}",
            "--save_grad=True",
            "--report_to=none",
        ]
        print(f"Running command for add_noise={add_noise}...")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            print(result.stdout)  # Output from the command
            if result.stderr:
                print(f"Error for add_noise={add_noise}:", result.stderr)
            subprocess.run(["rm", "-rf", output_dir])
        except Exception as e:
            print(f"Error running command for add_noise={add_noise}: {e}")
