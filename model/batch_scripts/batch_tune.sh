#!/bin/bash
#SBATCH --partition=artxpro6000
#SBATCH --nodes=1
#SBATCH --gres=gpu:rtx_pro_6000_1g.24gb
#SBATCH --account=ucb-general
#SBATCH --qos=gpu-normal
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out             # %x = job name, %j = job ID

# Usage: sbatch --job-name=<name> batch_scripts/batch_tune.sh <config> <trials for this job> [folds]
#   O3,  1 fold:  sbatch --job-name=tune_o3  batch_scripts/batch_tune.sh o3_base  10
#   NO2, 3 folds: sbatch --job-name=tune_no2 batch_scripts/batch_tune.sh no2_base 10 0,3,6
CONFIG=$1          # first word after the script name,  e.g. o3_base
N_TRIALS=$2        # second word, e.g. 10
FOLDS=${3:-0}      # third word if given, e.g. 0,3,6; otherwise fold 0

module purge
module load miniforge
conda activate /projects/mamu9533/envs/pcl   # your real env path

cd /projects/mamu9533/tempo-pcl/model        # your real repo path
python -u tuning.py --config $CONFIG --n-trials $N_TRIALS --folds $FOLDS