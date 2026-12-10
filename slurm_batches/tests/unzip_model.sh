#!/bin/bash
#SBATCH --job-name=unzip_model
#SBATCH --account=eecs553f26s001_class
#SBATCH --mail-user=towneib@umich.edu
#SBATCH --mail-type=BEGIN,END
#SBATCH --mem=70000m
#SBATCH --partition=standard
#SBATCH --time=00-01:00:00
#SBATCH --output=./%x_%j.out

eval "$(conda shell.bash hook)"
conda activate ece553_speech-bci

tar -xvf /home/towneib/language_model/languageModel.tar.gz -C /home/towneib/language_model
#python3 /home/towneib/ece553_reproducibility_challenge/pyversions/merge_data.py

conda deactivate
