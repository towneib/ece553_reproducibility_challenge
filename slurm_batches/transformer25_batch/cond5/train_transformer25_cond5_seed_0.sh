#!/bin/bash
#SBATCH --job-name=train_transformer25_holdout_cond5_seed0
#SBATCH --account=eecs553f26s001_class
#SBATCH --mail-user=towneib@umich.edu
#SBATCH --mail-type=BEGIN,END
#SBATCH --mem=40000m
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=00-08:00:00
#SBATCH --output=./%x_%j.out

eval "$(conda shell.bash hook)"
conda activate ece553_speech-bci

echo "GPUs assigned: $CUDA_VISIBLE_DEVICES"

nvidia-smi --query-gpu=index,name --format=csv

python3 /home/towneib/ece553_reproducibility_challenge/scripts/train_transformer.py 0 5

conda deactivate
