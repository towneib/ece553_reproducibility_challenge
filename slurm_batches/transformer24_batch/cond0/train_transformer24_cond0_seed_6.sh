#!/bin/bash
#SBATCH --job-name=train_transformer24_holdout_cond0_seed6
#SBATCH --account=eecs553f26s001_class
#SBATCH --mail-user=towneib@umich.edu
#SBATCH --mail-type=BEGIN,END
#SBATCH --mem=20000m
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=00-04:00:00
#SBATCH --output=./%x_%j.out

eval "$(conda shell.bash hook)"
conda activate ece553_speech-bci

python3 /home/towneib/ece553_reproducibility_challenge/scripts/train_transformer.py 6 0

conda deactivate
