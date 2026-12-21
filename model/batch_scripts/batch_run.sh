#!/bin/bash
#SBATCH --partition=artxpro6000
#SBATCH --nodes=1
#SBATCH --gres=gpu:rtx_pro_6000_1g.24gb
#SBATCH --account=ucb-general
#SBATCH --qos=gpu-normal
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out             # %x = job name, %j = job ID

# Usage: sbatch --job-name=<name> batch_scripts/folds.sh <config> <fold type>
#   e.g. sbatch --job-name=o3_geo batch_scripts/folds.sh o3_base GEOGRAPHIC
CONFIG=$1          # first word after folds.sh,  e.g. o3_base
FOLD_TYPE=$2       # second word after folds.sh, e.g. GEOGRAPHIC

module purge
module load miniforge
conda activate /projects/mamu9533/envs/pcl   # your real env path

cd /projects/mamu9533/tempo-pcl/model        # your real repo path
python -u training_loop.py --config $CONFIG --fold-type $FOLD_TYPE