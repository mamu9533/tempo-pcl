#!/bin/bash
#SBATCH --job-name=o3_folds
#SBATCH --partition=<gpu partition>        # whatever you used for your interactive GPU session
#SBATCH --gres=gpu:1
#SBATCH --account=ucb-general
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out            # %x = job name, %j = job ID

module purge
module load miniforge                      # or however you activate conda on Alpine
conda activate pcl

cd /projects/mamu9533/tempo-pcl/model      # adjust to your repo path
python -u training_loop.py --config o3_base --fold-type SPATIAL --run-dir runs/o3_base