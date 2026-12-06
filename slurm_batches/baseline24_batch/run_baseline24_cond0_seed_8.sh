#!/bin/bash
#SBATCH --job-name=baseline_transformer24_cond0_seed8
#SBATCH --account=eecs553f26s001_class
#SBATCH --mail-user=towneib@umich.edu
#SBATCH --mail-type=BEGIN,END
#SBATCH --mem=100000m
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output=./%x_%j.out
#SBATCH --time=00-00:30:00

eval "$(conda shell.bash hook)"
conda activate ece553_speech-bci

python3 /home/towneib/ece553_reproducibility_challenge/pyversions/n_gram_lm_dietcorp.py 8 'baseline' 0

conda deactivate
