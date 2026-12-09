import pickle

dataSave = "/home/towneib/ece553_reproducibility_challenge/25/holdout_data_cond5"

print("STARTING")

with open(f"{dataSave}_part1.pkl", "rb") as f:

    part1 = pickle.load(f)

print("Loaded part 1")

with open(f"{dataSave}_part2.pkl", "rb") as f:

    part2 = pickle.load(f)

print("Loaded part 2")

allDatasets = {}

allDatasets['train'] = part1['train']

#allDatasets['train'].append(part2['train'])



allDatasets['test'] = part1['test']

allDatasets['test'].extend(part2['test'])



print(len(allDatasets['train']))

print(len(allDatasets['test']))



with open(f"{dataSave}.pkl", "wb") as f:

    pickle.dump(allDatasets, f)



print("DONE")
