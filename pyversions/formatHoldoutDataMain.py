import pickle
import os
import re
import scipy
import numpy as np
import tqdm

import formatCompetitionDataHelpers24 as h
import formatCompetitionDataHelpers25 as h2

# Needed for G2P package to work (graphene to phoneme)
# import nltk
# nltk.download('averaged_perceptron_tagger_eng')


"""
Set data and save directories
"""

server = 'towneib' # Current user
year = '24' # Year of the competition
logBoth = True # Whether you are planning to save log-normalized data
output_type = 'phoneme' # What is output by the transformer. Other options are 'char' and 'both'

holdout_condition = 1 # 0 = train on 15, holdout next 5, 1 = train on 12, holdout next 8

if server == 'towneib':
    root = '/home/towneib/ece553_reproducibility_challenge'
    if year == '24':
        dataDir = root + '/brain2text24/competitionData' # Directly downloaded from Dryad
        if logBoth:
            dataSave = root + f'/brain2text24/data_log_both/holdout_data_cond{holdout_condition}_log_both.pkl'
        else:
            dataSave = root + f'/brain2text24/data/holdout_data_cond{holdout_condition}.pkl'
    elif year == '25': # NOT FULLY IMPLEMENTED
        dataDir = root + '/brain2text25/hdf5_data_final' # Directly downloaded from Dryad
        if logBoth:
                dataSave = root + '/brain2text25/holdout_data_log_both'
        else:
                dataSave = root + '/brain2text25/holdout_data'

if output_type == 'char':
    dataSave = f"{dataSave}_char"
    
if output_type == 'both':
    dataSave = f"{dataSave}_char_and_phoneme"
    
print("=========== CHOSEN DIRECTORIES ===========")
print("Data: " + dataDir + "\nSave: " + dataSave + "\n")

"""
Define list of session names (from competition data)
"""
if year == '24':
    # Create a list of all of the possible session names (all have training and val but not necessarily holdout)
    sessionNames = ['t12.2022.04.28',  't12.2022.05.26',  't12.2022.06.21',  't12.2022.07.21',  't12.2022.08.13',
    't12.2022.05.05',  't12.2022.06.02',  't12.2022.06.23',  't12.2022.07.27',  't12.2022.08.18',
    't12.2022.05.17',  't12.2022.06.07',  't12.2022.06.28',  't12.2022.07.29',  't12.2022.08.23',
    't12.2022.05.19',  't12.2022.06.14',  't12.2022.07.05',  't12.2022.08.02',  't12.2022.08.25',
    't12.2022.05.24',  't12.2022.06.16',  't12.2022.07.14',  't12.2022.08.11']

    # Create a skip days list -> skip 7.29 because of equipment failure, skip 8.18, 8.23, and 8.25 because they are silent speaking days,
    # which is what the transformers paper did.

    # One of the blocks in formatCompetitionData.ipynb also skipped 06.23 because it is a silent speaking day, but that results in only having 14 training days instead
    # of 15, so I'm including it for now to match what the text of the paper says. One of the other blocks in the .ipynb did include it, so I'm just going with it.
    skip_days = ['07.29', '08.18', '08.23', '08.25']
elif year == '25':
     sessionNames = ['t15.2025.04.13']

sessionNames.sort()

trainDatasets = []
testDatasets = []
competitionDatasets = []

if year == '24':
    # Select which days will be the heldout days based on the holdout condition (these dates match those used in the paper. It can be confirmed by looking at the
    # x-axes of Figure 2's panels and seeing if the tick marks line up with the dates)
    if holdout_condition == 0:
        evaluation_days = ['07.21', '07.27', '08.02', '08.11', '08.13'] 
    if holdout_condition == 1:
        evaluation_days = ['06.28', '07.05', '07.14', '07.21', '07.27', '08.02', '08.11', '08.13'] 

    # Variables to count how many days have been added to each split
    trainCount = 0
    evalCount = 0
    for dayIdx in range(len(sessionNames)): # Most of the following code is adapted from the author's formatCompetitionData.ipynb file

        if sessionNames[dayIdx][-5:] in skip_days: # Checks if the last five characters of the session name (== MM.DD) is in skip_days
            print("Skipping day: ", sessionNames[dayIdx][-5:])
            continue
            
        if sessionNames[dayIdx][-5:] in evaluation_days: # Check if the current day is in the list of heldout days            
            
            evalCount += 1 # Count the number of eval days to make sure things worked
            
            print(f"Placing {sessionNames[dayIdx]} in test/comp")
            
            # Put both train and test data for held-out days into "test (really val)" as done in the original paper.
            testDataset1 = h.getDataset(dataDir + '/train/' + sessionNames[dayIdx] + '.mat', logBoth, output_type=output_type)
            testDataset2 = h.getDataset(dataDir + '/test/' + sessionNames[dayIdx] + '.mat', logBoth, output_type=output_type)
            testDataset = h.combine_dicts(testDataset1, testDataset2)
            testDatasets.append(testDataset)
            
        else: # If the day isn't heldout or skipped, it must be a training day
            
            trainCount += 1
            
            print(f"Placing {sessionNames[dayIdx]} in train")
            
            # Put both train and test data for non held-out days into train like done in the paper
            trainDataset1 = h.getDataset(dataDir + '/train/' + sessionNames[dayIdx] + '.mat', logBoth, output_type=output_type)
            trainDataset2 = h.getDataset(dataDir + '/test/' + sessionNames[dayIdx] + '.mat', logBoth, output_type=output_type)
            trainDataset = h.combine_dicts(trainDataset1, trainDataset2) 
            trainDatasets.append(trainDataset)
                
    print("Training days: ", trainCount)
    print("Eval days: ", evalCount)
        

# Calculate the splits by summing the lengths of the 'sentence_dat' arrays for all datasets in each list of datasets
numtrain = 0
for trainDataset in trainDatasets:
    numtrain += len(trainDataset['sentenceDat'])

print("Total number of training sentences: ", numtrain)

# Calculate the number of validation sentences by day for all datasets
num_val = np.zeros(len(evaluation_days))
for day_idx, testDataset in enumerate(testDatasets):
    num_val[day_idx] = len(testDataset['sentenceDat'])

for idx, val in enumerate(num_val):
    print(f"Number of test sentences for holdout day {idx}: {val}")


# Package up the results and save them accordingly
print("Saving results...")
allDatasets = {}
allDatasets['train'] = trainDatasets
allDatasets['test'] = testDatasets
with open(dataSave, 'wb') as handle:
    pickle.dump(allDatasets, handle)

print("DONE")








