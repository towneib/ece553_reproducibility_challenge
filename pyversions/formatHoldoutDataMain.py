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
year = '25' # Year of the competition
logBoth = True # Whether you are planning to save log-normalized data
output_type = 'phoneme' # What is output by the transformer. Other options are 'char' and 'both'
saveData = True
only_6v = True

holdout_condition = 7 # 0 = train on 15, holdout next 5, 1 = train on 12, holdout next 8, 2 and 3 are extended version of 0 and 1, respectively, made for the '25 data

if server == 'towneib':
    root = '/home/towneib/ece553_reproducibility_challenge'
    if year == '24':
        dataDir = root + '/brain2text24/competitionData' # Directly downloaded from Dryad
        if logBoth:
            dataSave = root + f'/brain2text24/data_log_both/holdout_data_cond{holdout_condition}_log_both.pkl'
        else:
            dataSave = root + f'/brain2text24/data/holdout_data_cond{holdout_condition}.pkl'
    elif year == '25':
        dataDir = root + '/brain2text25/hdf5_data_final' # Directly downloaded from Dryad
        dataSave = root + f'/brain2text25/data/holdout_data_cond{holdout_condition}_part1.pkl'#.pkl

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

    # Select which days will be the heldout days based on the holdout condition (these dates match those used in the paper. It can be confirmed by looking at the
    # x-axes of Figure 2's panels and seeing if the tick marks line up with the dates)
    if holdout_condition == 0:
        evaluation_days = ['07.21', '07.27', '08.02', '08.11', '08.13'] 
    if holdout_condition == 1:
        evaluation_days = ['06.28', '07.05', '07.14', '07.21', '07.27', '08.02', '08.11', '08.13'] 


elif year == '25':
    sessionNames = ['t15.2023.08.11', 't15.2023.08.25', 't15.2023.09.24', 't15.2023.10.08', 't15.2023.10.22', 't15.2023.11.19', 't15.2023.12.10', 't15.2024.03.03', 't15.2024.04.25', 't15.2024.07.19',
    't15.2025.01.12', 't15.2025.04.13', 't15.2023.08.13', 't15.2023.08.27', 't15.2023.09.29', 't15.2023.10.13', 't15.2023.11.03', 't15.2023.11.26', 't15.2023.12.17', 't15.2024.03.08', 't15.2024.04.28',
    't15.2024.07.21', 't15.2025.03.14', 't15.2023.08.18', 't15.2023.09.01', 't15.2023.10.01', 't15.2023.10.15', 't15.2023.11.04', 't15.2023.12.03', 't15.2023.12.29', 't15.2024.03.15', 't15.2024.05.10',
    't15.2024.07.28', 't15.2025.03.16', 't15.2023.08.20', 't15.2023.09.03', 't15.2023.10.06', 't15.2023.10.20', 't15.2023.11.17', 't15.2023.12.08', 't15.2024.02.25', 't15.2024.03.17', 't15.2024.06.14',
    't15.2025.01.10', 't15.2025.03.30']

    # Skipping the days that have non switchboard, opentext, or 50-word as train or val data to be semi-consistent with the '24 data/what the paper did
    # Skipping 03.03, 04.25, and 04.28 so the test days only have switchboard train and test data like in the original paper
    skip_days = []#['10.22', '11.03', '11.04', '11.17', '11.19', '11.26', '12.03', '12.08', '12.10', '12.17', '12.29', '03.03', '04.25', '04.28'] 

    # Select which days will be heldout based on the holdout condition
    if holdout_condition == 0: # Train on 15 days, eval on 5 later ones (they aren't the exact next five because I wanted ones that were only switchboard for consistency)
        evaluation_days = ['10.20', '02.25', '03.08', '03.15', '03.17']
        specific_testblocks = {}#{'10.13': [5], '10.20': [-99]} # Keeping only the blocks of the val data that are switchboard, opentext, or 50-word for training -> -99 means skip the set entirely
    if holdout_condition == 1: # Train on 12 days, eval on 8 later ones (they aren't the exact next eight because I wanted ones that were only switchboard for consistency)
        evaluation_days = ['10.08', '10.13', '10.15', '10.20', '02.25', '03.08', '03.15', '03.17']
        specific_testblocks = {}#{'10.08': [-99], '10.13': [5], '10.15': [10], '10.20': [-99]} # Keeping only the blocks of the data that are switchboard for test now that these days are in the evaluation set -> -99 means skip the set entirely
    if holdout_condition == 2: # Train on 15 days, eval on condition 0 ones + the rest that are switchboard until the end
        evaluation_days = ['10.20', '10.22', '11.03', '11.04', '11.17', '11.19', '11.26', '12.03', '12.08', '12.10', '12.17', '12.29', '02.25', '03.03', '03.08', '03.15', '03.17', '04.25', '04.28', '05.10', '06.14', '07.19', '07.21', '07.28', '01.10', '01.12', '03.14', '03.16', '03.30', '04.13']
        specific_testblocks = {}#{'10.13': [5], '10.20': [-99]}
    if holdout_condition == 3: # Train on 12 days, eval on condition 1 ones + the rest that are switchboard until the end
        evaluation_days = ['10.08', '10.13', '10.15', '10.20', '10.22', '11.03', '11.04', '11.17', '11.19', '11.26', '12.03', '12.08', '12.10', '12.17', '12.29', '02.25', '03.03', '03.08', '03.15', '03.17', '04.25', '04.28', '05.10', '06.14', '07.19', '07.21', '07.28', '01.10', '01.12', '03.14', '03.16', '03.30', '04.13']
        specific_testblocks = {}#{'10.08': [-99], '10.13': [5], '10.15': [10], '10.20': [-99]}
    if holdout_condition == 4: # Train up until large spike (and not including it) that we saw when only training with the 6v arrays
            evaluation_days = ['11.26', '12.03', '12.08', '12.10', '12.17', '12.29', '02.25', '03.03', '03.08', '03.15']
            specific_testblocks = {}#{'10.13': [5], '10.20': [-99]}
    if holdout_condition == 5: # Cond2 but with all 256 electrodes
        evaluation_days = ['12.08', '12.10', '12.17', '12.29', '02.25', '03.03', '03.08', '03.15', '03.17', '04.25', '04.28', '05.10', '06.14', '07.19', '07.21', '07.28', '01.10', '01.12', '03.14', '03.16', '03.30', '04.13'] #['10.20', '10.22', '11.03', '11.04', '11.17', '11.19', '11.26', '12.03'] # '12.08', '12.10', '12.17', '12.29', '02.25', '03.03', '03.08', '03.15', '03.17', '04.25', '04.28', '05.10', '06.14', '07.19', '07.21', '07.28', '01.10', '01.12', '03.14', '03.16', '03.30', '04.13']
        specific_testblocks = {}#{'10.13': [5], '10.20': [-99]}
        only_6v = False
    if holdout_condition == 6: # Cond3 but wiht all 256 electrodes
        evaluation_days = ['12.03', '12.08', '12.10', '12.17', '12.29', '02.25', '03.03', '03.08', '03.15', '03.17', '04.25', '04.28', '05.10', '06.14', '07.19', '07.21', '07.28', '01.10', '01.12', '03.14', '03.16', '03.30', '04.13']#['10.08', '10.13', '10.15', '10.20', '10.22', '11.03', '11.04', '11.17', '11.19', '11.26'] #, '12.03', '12.08', '12.10', '12.17', '12.29', '02.25', '03.03', '03.08', '03.15', '03.17', '04.25', '04.28', '05.10', '06.14', '07.19', '07.21', '07.28', '01.10', '01.12', '03.14', '03.16', '03.30', '04.13']
        specific_testblocks = {}
        only_6v = False
    if holdout_condition == 7: # Adding 2 more training days so freq words is in the training dataset
        evaluation_days = ['11.03', '11.04', '11.17', '11.19', '11.26', '12.03'] #['12.08', '12.10', '12.17', '12.29', '02.25', '03.03', '03.08', '03.15', '03.17', '04.25', '04.28', '05.10', '06.14', '07.19', '07.21', '07.28', '01.10', '01.12', '03.14', '03.16', '03.30', '04.13']
        specific_testblocks = {}
        only_6v = True
sessionNames.sort()

trainDatasets = []
testDatasets = []
competitionDatasets = []

if year == '24':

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

# Not all of the days have val/test data, so check for the existence of the file prior to trying to load the data_val.hdf5 file
if year == '25':

    # Variables to count how many days have been added to each split
    trainCount = 0
    evalCount = 0
    for dayIdx in range(len(sessionNames)): # Most of the following code is adapted from the author's formatCompetitionData.ipynb file

        if sessionNames[dayIdx][-5:] in skip_days: # Checks if the last five characters of the session name (== MM.DD) is in skip_days
            print("Skipping day: ", sessionNames[dayIdx][-5:])
            continue
            
        if sessionNames[dayIdx][-5:] in evaluation_days: # Check if the current day is in the list of heldout days            
            
            evalCount += 1 # Count the number of eval days to make sure things worked
            
            # Use all blocks for the data_train files (there isn't a case where we need to exclude blocks like there is for the val data)
            blocklist = None
           
            # Put both train and val data for held-out days into "test (really val)" as done in the original paper.
            testDataset1 = h2.getDataset(dataDir + '/' + sessionNames[dayIdx] + '/data_train.hdf5', blocklist, False, output_type=output_type, only_6v=only_6v)

            # Check for existence of the data_val.hdf5 file before executing the rest of the code
            if(not os.path.exists(dataDir + '/' + sessionNames[dayIdx] + '/data_val.hdf5')):
                print(f"Placing {sessionNames[dayIdx]} in test/comp ({len(testDataset1['blockNums'])} train, 0 val)")
                testDatasets.append(testDataset1)
                continue

            # Check to see if the current day is in specific_blocks, update blocklist if so
            if(sessionNames[dayIdx][-5:] in specific_testblocks.keys()):
                blockList = specific_testblocks[sessionNames[dayIdx][-5:]]

            testDataset2 = h2.getDataset(dataDir + '/' + sessionNames[dayIdx] + '/data_val.hdf5', blocklist, False, output_type=output_type, only_6v=only_6v)
            testDataset = h.combine_dicts(testDataset1, testDataset2)
            testDatasets.append(testDataset)

            print(f"Placing {sessionNames[dayIdx]} in test/comp ({len(testDataset1['blockNums'])} train, {len(testDataset2['blockNums'])} val)")
            
        else: # If the day isn't heldout or skipped, it must be a training day
            # continue
            trainCount += 1

            # Use all blocks for the data_train files (there isn't a case where we need to exclude blocks like there is for the val data)
            blocklist = None
            
            # Put both train and val data for non held-out days into train like done in the paper
            trainDataset1 = h2.getDataset(dataDir + '/' + sessionNames[dayIdx] + '/data_train.hdf5', blocklist, False, output_type=output_type, only_6v=only_6v)

            # Check for existence of the data_test.hdf5 file before executing the rest of the code
            if(not os.path.exists(dataDir + '/' + sessionNames[dayIdx] + '/data_val.hdf5')):
                print(f"Placing {sessionNames[dayIdx]} in train ({len(trainDataset1['blockNums'])} train, 0 val)")
                trainDatasets.append(trainDataset1)
                continue

            # Check to see if the current day is in specific_blocks, update blocklist if so
            if(sessionNames[dayIdx][-5:] in specific_testblocks.keys()):
                blockList = specific_testblocks[sessionNames[dayIdx][-5:]]

            trainDataset2 = h2.getDataset(dataDir + '/' + sessionNames[dayIdx] + '/data_val.hdf5', blocklist, False, output_type=output_type, only_6v=only_6v)
            trainDataset = h.combine_dicts(trainDataset1, trainDataset2) 
            trainDatasets.append(trainDataset)

            print(f"Placing {sessionNames[dayIdx]} in train ({len(trainDataset1['blockNums'])} train, {len(trainDataset2['blockNums'])} val)")

        # For the conditions that don't use all of the remaining days, exit after adding the last evaluation day
        if sessionNames[dayIdx][-5:] == evaluation_days[-1]:
            break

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
if saveData == True:
    print("Saving results...")

    allDatasets = {}
    allDatasets['train'] = trainDatasets
    allDatasets['test'] = testDatasets 

    print(len(allDatasets['train']))
    print(len(allDatasets['test']))
    with open(dataSave, 'wb') as handle:
        pickle.dump(allDatasets, handle)

print("DONE")








