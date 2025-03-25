#!/bin/bash
# The interpreter used to execute the script

#“#SBATCH” directives that convey submission options:

#SBATCH --job-name=run_collect_stats
#SBATCH --mail-user=panyj@umich.edu
#SBATCH --mail-type=BEGIN,END
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --mem-per-gpu=40g
#SBATCH --ntasks-per-node=4
#SBATCH --time=18:00:00
#SBATCH --account=mahlke0
#SBATCH --partition=spgpu
#SBATCH --output=./logs/%x-%j.log

source ~/llm/venv_llm/bin/activate
# bash script/eval/lm_eval.sh
# bash script/run_train_fpx_configs.sh --config_file script/gl/openllama_50k_est_err_config.json --use_accelerate --precision bf16
#bash script/run_collect_stats.sh --config_file script/gl/openllama_50k_est_err_config.json --use_accelerate
#python script/generate_fpx_configs.py --config_file script/gl/openllama_50k_est_err_config.json --efficiency_saving 0.5
bash run_resume_train.sh --config_file script/gl/openllama_50k_est_err_config.json --use_accelerate --efficiency_saving 0.5
deactivate
