#!/bin/bash
# The interpreter used to execute the script

#“#SBATCH” directives that convey submission options:

#SBATCH --job-name=notebook
#SBATCH --mail-user=panyj@umich.edu
#SBATCH --mail-type=BEGIN,END
#SBATCH --nodes=1
#SBATCH --mem-per-cpu=2g
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --time=6:00:00
#SBATCH --account=mahlke0
#SBATCH --partition=standard
#SBATCH --output=./logs/%x-%j.log

source ~/llm/venv_llm/bin/activate
python analysis/get_gt_weight_diff.py
deactivate