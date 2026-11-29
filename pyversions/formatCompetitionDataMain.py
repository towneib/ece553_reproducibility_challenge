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
logBoth = False # Whether you are planning to save log-normalized data, is disabled in the '25 code because the data is already normalized
output_type = 'phoneme' # What is output by the transformer. Other options are 'char' and 'both'

if server == 'towneib':
    root = '/home/towneib/ece553_reproducibility_challenge'
    if year == '24':
        dataDir = root + '/brain2text24/competitionData' # Directly downloaded from Dryad
        if logBoth:
            dataSave = root + '/brain2text24/data_log_both'
        else:
            dataSave = root + '/brain2text24/data'
    elif year == '25': # NOT FULLY IMPLEMENTED
        dataDir = root + '/brain2text25/hdf5_data_final' # Directly downloaded from Dryad
        if logBoth:
                dataSave = root + '/brain2text25/data_log_both'
        else:
                dataSave = root + '/brain2text25/data'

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
     sessionNames = ['t15.2025.04.13']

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

"""
Keys in a single one of the training .mat files:
- 'sentenceText'
- 'tx1'
- 'tx2'
- 'tx3'
- 'tx4'
- 'spikePow'
- 'blockIdx'

"""

#data24 = h.getDataset(root + '/brain2text24/competitionData/competitionHoldOut/t12.2022.05.26.mat', logBoth)
# data_test.hdf5, data_train.hdf5, data_val.hdf5

#blocklist = [8]
#data25 = h.load_h5py_file(dataDir + '/' + sessionNames[0] + '/data_test.hdf5')
#data25test = h2.getDataset(dataDir + '/' + sessionNames[0] + '/data_train.hdf5', blocklist, logBoth)

# In 25' version, "test" is the holdout data

data25test = h2.getDataset(dataDir + '/' + sessionNames[0] + '/data_test.hdf5', None, True)
data25val = h2.getDataset(dataDir + '/' + sessionNames[0] + '/data_val.hdf5')
print("DONE")








