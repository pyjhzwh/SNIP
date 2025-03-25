#!/bin/bash
# The interpreter used to execute the script

#“#SBATCH” directives that convey submission options:

#SBATCH --job-name=lm_eval
#SBATCH --mail-user=panyj@umich.edu
#SBATCH --mail-type=BEGIN,END
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --mem-per-gpu=40g
#SBATCH --ntasks-per-node=4
#SBATCH --time=4:00:00
#SBATCH --account=mahlke0
#SBATCH --partition=spgpu
#SBATCH --output=./logs/%x-%j.log

source ~/llm/venv_llm/bin/activate
# bash script/run_collect_stats.sh --config_file script/gl/openllama_10k_est_err_config.json --use_accelerate
bash script/eval/lm_eval.sh
# bash run_fp4_save_wgrad.sh --config_file script/gl/openllama_100k_est_err_config.json --use_accelerate --fp4_layer_name 25.mlp.up_proj
# bash run_fp4_save_wgrad.sh --config_file script/gl/openllama_100k_est_err_config.json --use_accelerate --fp4_layer_name 25.mlp.down_proj
deactivate
