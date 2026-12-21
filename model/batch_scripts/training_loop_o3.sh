#!/bin/bash
#SBATCH --job-name=o3_folds
#SBATCH --partition=artxpro6000
#SBATCH --nodes=1
#SBATCH --gres=gpu:rtx_pro_6000_1g.24gb
#SBATCH --account=ucb-general
#SBATCH --qos=gpu-normal
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out             # %x = job name, %j = job ID

module purge
module load miniforge
conda activate /projects/mamu9533/envs/pcl   # adjust to the real path of your env

cd /projects/mamu9533/tempo-pcl/model        # adjust to your repo path
python -u training_loop.py --config o3_base --fold-type SPATIAL --run-dir runs/o3_base