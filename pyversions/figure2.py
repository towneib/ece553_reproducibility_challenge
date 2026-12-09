import pickle
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


baseDir = '/home/towneib/ece553_reproducibility_challenge/results/'

year = '25'

dietcorpDir = baseDir + f"dietcorp_{year}/"
baselineDir = baseDir + f"baseline_{year}/"

seedList = [0] # Seeds that I ran

if year == '24':
    condList = [0, 1] # Condition 0 and 1 are the '24 data

elif year == '25':
    condList = [2] # Condition 2 and 3 are the '25 data
else:
    print("INVALID YEAR")
    exit()

num_points = [5, 8, 30, 33] # The number of evaluation days by condition

# Set up np.array to hold results based on condition
dietcorp_results = {cond: None for cond in condList}
baseline_results = {cond: None for cond in condList}
adaptation_results = {cond: None for cond in condList}

dietcorp_means = {cond: np.zeros(num_points[cond]) for cond in condList}
dietcorp_sems = {cond: np.zeros(num_points[cond]) for cond in condList}

baseline_means = {cond: np.zeros(num_points[cond]) for cond in condList}
baseline_sems = {cond: np.zeros(num_points[cond]) for cond in condList}

adaptation_means = {cond: np.zeros(7) for cond in condList}
adaptation_sems = {cond: np.zeros(7) for cond in condList}

# Just plotting dietcorp with 64 augmentations for the dietcorp vs baseline plots like in the original paper
for cond in condList:
    dietcorp_results[cond] = np.zeros((len(seedList), num_points[cond])) # Array is number of seeds x number of eval days
    baseline_results[cond] = np.zeros_like(dietcorp_results[cond])

    adaptation_results[cond] = np.zeros((len(seedList), 7)) # Doing powers of 2 from 0 to 6 (1 to 64 adaptations)

    for idx, seed in enumerate(seedList):
        with open(f"{dietcorpDir}transformer{year}_holdout_cond{cond}_seed_{seed}/transformer{year}_holdout_cond{cond}_diet64corp_results.pkl", "rb") as f:
            dietcorp_results[cond][idx, :] = pickle.load(f)[seed]
        with open(f"{baselineDir}transformer{year}_holdout_cond{cond}_seed_{seed}/transformer{year}_holdout_cond{cond}_baseline_results.pkl", "rb") as f:
            baseline_results[cond][idx, :] = pickle.load(f)[seed]

        # for pwr in range(0, 7):
        #     with open(f"{dietcorpDir}transformer{year}_holdout_cond{cond}_seed_{seed}/transformer{year}_holdout_cond{cond}_diet{2**pwr}corp_results_all_days.pkl", "rb") as f:
        #         adaptation_results[cond][idx, -(pwr + 1)] = pickle.load(f)[seed] # Fill in results such that the result for 64 is in [0] and the reuslt for 1 is in [6]

    # Calculate the means and sems across seeds
    dietcorp_results[cond] *= 100 # Convert into percentages
    dietcorp_means[cond] = np.mean(dietcorp_results[cond], axis=0) # Takes average across seeds
    dietcorp_sems[cond] = np.std(dietcorp_results[cond], axis=0)/np.sqrt(len(seedList)) # Finds SEMs across seeds

    baseline_results[cond] *= 100 # Convert into percentages
    baseline_means[cond] = np.mean(baseline_results[cond], axis=0) # Takes average across seeds
    baseline_sems[cond] = np.std(baseline_results[cond], axis=0)/np.sqrt(len(seedList)) # Finds SEMs across seeds

    # adaptation_results[cond] *= 100 # Convert into percentages
    # adaptation_means[cond] = np.mean(adaptation_results[cond], axis=0) # Takes average across seeds
    # adaptation_sems[cond] = np.std(adaptation_results[cond], axis=0)/np.sqrt(len(seedList)) # Finds SEMs across seeds

# From Jesse's plotting code (good sizes for papers) with some modifications
mpl.rcParams['font.family'] = 'Arial'
mpl.rcParams['font.size'] = 8
mpl.rcParams['axes.titlesize'] = 10
mpl.rcParams['axes.titleweight'] = 'bold'
mpl.rcParams['figure.titlesize'] = 10
mpl.rcParams['figure.titleweight'] = 'bold'
mpl.rcParams['axes.labelsize'] = 8
mpl.rcParams['legend.fontsize'] = 6
mpl.rcParams['xtick.labelsize'] = 8
mpl.rcParams['ytick.labelsize'] = 8
mpl.rcParams['pdf.fonttype'] = 42 # May not need, is to unsure text is saved as text in PDFs

# Turn off top and left lines of plot frame
mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['axes.spines.top'] = False

fig = plt.figure(figsize=(5.5, 1.75), layout='constrained')
holdout_ax = fig.subplots(1,3)

baseline_color = "#C1A4CE"
baseline_sem_color = "#EFE8F2"
dietcorp_color = "#B5D8A7"
dietcorp_sem_color = "#ECF5E9"

# Code from Copilot to generate just a circle icon for the legend instead of one with a line through it (modified for my plot)
dietcorp_handle = Line2D([0], [0], 
                       color='white',      # line color (hidden by marker)
                       marker='o',         # circle marker
                       markerfacecolor=dietcorp_color,  # fill color
                       markersize=7,      # size of the circle
                       linestyle='none')   # no line

baseline_handle = Line2D([0], [0], 
                       color='white',      # line color (hidden by marker)
                       marker='o',         # circle marker
                       markerfacecolor=baseline_color,  # fill color
                       markersize=7,      # size of the circle
                       linestyle='none')   # no line

xvals = {0: range(1, 6), 1: range(1,9), 2: range(1, 31), 3: range(1, 34), 'adaptations': range(1, 8)}
yvals = {0: [20, 25, 30, 35], 1: [25, 35, 45, 55, 65], 'adaptations24': [25, 35, 45]}
labels = {0: ['5', '13', '19', '28', '30'], 1: ['5', '12', '21', '28', '34', '40', '49', '51'], 
          2: ['5', '7', '19', '20', '33', '35', '42', '49', '54', '56', '63', '75', '133', '139', '144', '151', '153', '192', '195', '207', '242', '277', '279', '286', '452', '454', '515', '517', '531', '545'],
          3: ['2', '7', '9', '14', '16', '28', '29', '42', '44', '51', '58', '63', '65', '72', '84', '142', '148', '153', '160', '162', '201', '204', '216', '251', '286', '288', '295', '461', '463', '524', '526', '540', '554'],
          'adaptations': ['64', '32', '16', '8', '4', '2', '1']}
ylims = {0: [20, 35], 1: [24, 70], 2:[0, 100], 3:[0, 100], 'adaptations24': [20, 53], 'adaptations25': [0, 100]}


for idx, cond in enumerate(condList):
    holdout_ax[idx].plot(xvals[cond], baseline_means[cond], color=baseline_color, marker='o', markersize=3, linewidth=1)
    holdout_ax[idx].fill_between(xvals[cond], baseline_means[cond]-baseline_sems[cond], baseline_means[cond]+baseline_sems[cond], color=baseline_sem_color)
    holdout_ax[idx].plot(xvals[cond], dietcorp_means[cond], color=dietcorp_color, marker='o', markersize=3, linewidth=1)
    holdout_ax[idx].fill_between(xvals[cond], dietcorp_means[cond]-dietcorp_sems[cond], dietcorp_means[cond] + dietcorp_sems[cond], color=dietcorp_sem_color)
    holdout_ax[idx].set_xticks(ticks=xvals[cond], labels=labels[cond])
    #holdout_ax[idx].set_yticks(ticks=yvals[cond])
    holdout_ax[idx].set_ylim(ylims[cond])
    holdout_ax[idx].tick_params(axis='both', which='both', length=0) # Turn off tick marks

    holdout_ax[idx].set_xlabel("Days since last training day")

    # Change spine thickness
    holdout_ax[idx].spines['left'].set_linewidth(0.8)
    holdout_ax[idx].spines['bottom'].set_linewidth(0.8)

    # For the third plot (that both conditions are plotted on)
    # holdout_ax[2].plot(xvals['adaptations'], adaptation_means[cond], color=dietcorp_color, marker='o', markersize=3, linewidth=1)
    # holdout_ax[2].fill_between(xvals['adaptations'], adaptation_means[cond]-adaptation_sems[cond], adaptation_means[cond]+adaptation_sems[cond], color=dietcorp_sem_color)

# Specific to subplot 0
holdout_ax[0].set_ylabel("Word error rate (%)")
# Plotting the legend
holdout_ax[0].legend([baseline_handle, dietcorp_handle], 
                       ['No Adaptation', 'DietCORP'], 
                       ncols=2, 
                       loc='lower center',
                       bbox_to_anchor=(0.5, 1.05),
                       frameon=False)  

# Specific to subplot 2
holdout_ax[2].set_xticks(ticks=xvals['adaptations'], labels=labels['adaptations'])
#holdout_ax[2].set_yticks(ticks=yvals[f"adaptations{year}"])
holdout_ax[2].set_ylim(ylims[f"adaptations{year}"])
holdout_ax[2].tick_params(axis='both', which='both', length=0) # Turn off tick marks
holdout_ax[2].set_xlabel("Number of augmentations")
holdout_ax[2].spines['left'].set_linewidth(0.8)
holdout_ax[2].spines['bottom'].set_linewidth(0.8)

# Final year-specific modifications
if(year == '24'):
    holdout_ax[2].plot(xvals['adaptations'], 27*np.ones(len(xvals['adaptations'])), color=baseline_color, linestyle='dashed', linewidth=1)
    holdout_ax[2].plot(xvals['adaptations'], 50*np.ones(len(xvals['adaptations'])), color=baseline_color, linestyle='dashed', linewidth=1)

    holdout_ax[2].text(1.5, 24, "5 held-out days")
    holdout_ax[2].text(1.5, 47, "8 held-out days")

    holdout_ax[0].text(1, ylims[0][1], "5 held-out days")
    holdout_ax[1].text(1, ylims[1][1], "8 held-out days")


plt.show()
#fig.savefig("./test.png")

