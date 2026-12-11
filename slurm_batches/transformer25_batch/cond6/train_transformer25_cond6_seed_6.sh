#!/bin/bash
#SBATCH --job-name=train_transformer25_holdout_cond6_seed6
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

echo "Starting to unzip"

# Unzip the data into the scratch folder
tar -xzf /home/towneib/ece553_reproducibility_challenge/25/holdout_data_cond6.tar.gz --directory /scratch/eecs553f26s001_class_root/eecs553f26s001_class/towneib/ 

echo "Finished unzipping, starting to train"

python3 /home/towneib/ece553_reproducibility_challenge/scripts/train_transformer.py 6 6 $SLURM_SCRATCH

echo "Removing unzipped data"
rm /scratch/eecs553f26s001_class_root/eecs553f26s001_class/towneib/holdout_data_cond6.pkl

echo "All done :)"

conda deactivate
