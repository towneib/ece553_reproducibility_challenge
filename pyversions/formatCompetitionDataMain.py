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
logBoth = False # Whether you are planning to save log-normalized data, is disabled in the '25 code because the data is already normalized
output_type = 'phoneme' # What is output by the transformer. Other options are 'char' and 'both'
saveData = True

if server == 'towneib':
    root = '/home/towneib/ece553_reproducibility_challenge'
    if year == '24':
        dataDir = root + '/brain2text24/competitionData' # Directly downloaded from Dryad
        if logBoth:
            dataSave = root + '/brain2text24/data_log_both'
        else:
            dataSave = root + '/brain2text24/data/'
    elif year == '25':
        dataDir = root + '/brain2text25/hdf5_data_final' # Directly downloaded from Dryad
        dataSave = root + '/brain2text25/data/allDatasets.pkl'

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
    sessionNames = ['t12.2022.04.28',  't12.2022.05.26',  't12.2022.06.21',  't12.2022.07.21',  't12.2022.08.13',
    't12.2022.05.05',  't12.2022.06.02',  't12.2022.06.23',  't12.2022.07.27',  't12.2022.08.18',
    't12.2022.05.17',  't12.2022.06.07',  't12.2022.06.28',  't12.2022.07.29',  't12.2022.08.23',
    't12.2022.05.19',  't12.2022.06.14',  't12.2022.07.05',  't12.2022.08.02',  't12.2022.08.25',
    't12.2022.05.24',  't12.2022.06.16',  't12.2022.07.14',  't12.2022.08.11']
elif year == '25':
    sessionNames = ['t15.2023.08.11', 't15.2023.08.25', 't15.2023.09.24', 't15.2023.10.08', 't15.2023.10.22', 't15.2023.11.19', 't15.2023.12.10', 't15.2024.03.03', 't15.2024.04.25', 't15.2024.07.19',
        't15.2025.01.12', 't15.2025.04.13', 't15.2023.08.13', 't15.2023.08.27', 't15.2023.09.29', 't15.2023.10.13', 't15.2023.11.03', 't15.2023.11.26', 't15.2023.12.17', 't15.2024.03.08', 't15.2024.04.28',
        't15.2024.07.21', 't15.2025.03.14', 't15.2023.08.18', 't15.2023.09.01', 't15.2023.10.01', 't15.2023.10.15', 't15.2023.11.04', 't15.2023.12.03', 't15.2023.12.29', 't15.2024.03.15', 't15.2024.05.10',
        't15.2024.07.28', 't15.2025.03.16', 't15.2023.08.20', 't15.2023.09.03', 't15.2023.10.06', 't15.2023.10.20', 't15.2023.11.17', 't15.2023.12.08', 't15.2024.02.25', 't15.2024.03.17', 't15.2024.06.14',
        't15.2025.01.10', 't15.2025.03.30']

sessionNames.sort()

trainDatasets = []
testDatasets = []
competitionDatasets = []

if year == '24':

    for dayIdx in range(len(sessionNames)):

        trainDataset = h.getDataset(dataDir + '/train/' + sessionNames[dayIdx] + '.mat', logBoth, output_type=output_type)
        testDataset = h.getDataset(dataDir + '/test/' + sessionNames[dayIdx] + '.mat', logBoth, output_type=output_type)

        trainDatasets.append(trainDataset)
        testDatasets.append(testDataset)

        if os.path.exists(dataDir + '/competitionHoldOut/' + sessionNames[dayIdx] + '.mat'):
            dataset = h.getDataset(dataDir + '/competitionHoldOut/' + sessionNames[dayIdx] + '.mat', logBoth, output_type=output_type)
            competitionDatasets.append(dataset)

    # Calculate the splits by summing the lengths of the 'sentence_dat' arrays for all datasets in each list of datasets
    numtrain = 0
    for trainDataset in trainDatasets:
        numtrain += len(trainDataset['sentenceDat'])

    print(numtrain)

#test = scipy.io.loadmat(dataDir + '/train/' + sessionNames[0] + '.mat')

if year == '25':

    # Variables to count how many days have been added to each split
    trainCount = 0
    valCount = 0
    testCount = 0
    for dayIdx in range(len(sessionNames)): # Most of the following code is adapted from the author's formatCompetitionData.ipynb file

        stats = np.zeros(3)

        # Use all blocks for the data_train files (there isn't a case where we need to exclude blocks like there is for the val data)
        blocklist = None
        if(os.path.exists(dataDir + '/' + sessionNames[dayIdx] + '/data_train.hdf5')):

            trainCount += 1

            # Put both train and val data for non held-out days into train like done in the paper
            trainDataset = h2.getDataset(dataDir + '/' + sessionNames[dayIdx] + '/data_train.hdf5', blocklist, False, output_type=output_type)
            trainDatasets.append(trainDataset)
            stats[0] = len(trainDataset['blockNums'])

        # Check for existence of the data_test.hdf5 file before executing the rest of the code
        if(os.path.exists(dataDir + '/' + sessionNames[dayIdx] + '/data_val.hdf5')):
            
            valCount += 1
            valDataset = h2.getDataset(dataDir + '/' + sessionNames[dayIdx] + '/data_val.hdf5', blocklist, False, output_type=output_type)
            testDatasets.append(valDataset)
            stats[1] = len(valDataset['blockNums'])

        if(os.path.exists(dataDir + '/' + sessionNames[dayIdx] + '/data_test.hdf5')):

            testCount += 1
            testDataset = h2.getDataset(dataDir + '/' + sessionNames[dayIdx] + '/data_test.hdf5', blocklist, True, output_type=output_type)
            competitionDatasets.append(testDataset)
            stats[2] = len(testDataset['blockNums'])

        print(f"Adding {sessionNames[dayIdx]} ({stats[0]} train, {stats[1]} val, {stats[2]} test)")

    print("Training days: ", trainCount)
    print("Val days: ", valCount)
    print("Test days: ", testCount)    

# Print total sentences
total_train = 0
total_val = 0
total_test = 0
for trainDataset in trainDatasets:
    total_train += len(trainDataset['blockNums'])
for testDataset in testDatasets:
    total_val += len(testDataset['blockNums'])
for competitionDataset in competitionDatasets:
    total_test += len(competitionDataset['blockNums'])

print("Number of training sentences: ", total_train)
print("Number of validation sentences: ", total_val)
print("Number of test sentences: ", total_test)

# Package up the results and save them accordingly
if saveData == True:
    print("Saving results...")
    allDatasets = {}
    allDatasets['train'] = trainDatasets
    allDatasets['test'] = testDatasets
    allDatasets['competition'] = competitionDatasets
    with open(dataSave, 'wb') as handle:
        pickle.dump(allDatasets, handle)
print("DONE")








