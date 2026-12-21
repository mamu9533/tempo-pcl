#!/bin/bash
#SBATCH --job-name=no2_folds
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
python -u training_loop.py --config no2_base --fold-type SPATIAL --run-dir runs/no2_base