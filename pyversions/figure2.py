import pickle
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D


baseDir = '/home/towneib/ece553_reproducibility_challenge/results/'

year = '24'

dietcorpDir = baseDir + f"dietcorp_{year}/"
baselineDir = baseDir + f"baseline_{year}/"

saveFig = True

seedList = {0: [0, 6, 7, 8],
            1: [0, 6, 7, 8],
            2: [0, 6, 7, 8],
            3: [0, 7, 8],
            5: [0, 6],
            6: [0, 6] }

if year == '24':
    condList = [0, 1] # Condition 0 and 1 are the '24 data

elif year == '25':
    condList = [2, 3] # Condition 2 and 3 are the '25 data

else:
    print("INVALID YEAR")
    exit()

num_points = {0: 5,
              1: 8,
              2: 12,
              3: 15,
              5: 12,
              6: 15} # The number of evaluation days by condition -> Just recreating the 2024 data in this figure with a small extension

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
    dietcorp_results[cond] = np.zeros((len(seedList[cond]), num_points[cond])) # Array is number of seeds x number of eval days
    baseline_results[cond] = np.zeros_like(dietcorp_results[cond])

    adaptation_results[cond] = np.zeros((len(seedList[cond]), 7)) # Doing powers of 2 from 0 to 6 (1 to 64 adaptations)

    for idx, seed in enumerate(seedList[cond]):

        with open(f"{dietcorpDir}transformer{year}_holdout_cond{cond}_seed_{seed}/transformer{year}_holdout_cond{cond}_diet64corp_results.pkl", "rb") as f:
            dietcorp_results[cond][idx, :] = pickle.load(f)[seed][:num_points[cond]]
    
        with open(f"{baselineDir}transformer{year}_holdout_cond{cond}_seed_{seed}/transformer{year}_holdout_cond{cond}_baseline_results.pkl", "rb") as f:
            baseline_results[cond][idx, :] = pickle.load(f)[seed][:num_points[cond]]

        if(year == '25'):
            for pwr in range(0, 7):
                with open(f"{dietcorpDir}transformer{year}_holdout_cond{cond}_seed_{seed}/transformer{year}_holdout_cond{cond}_diet{2**pwr}corp_results.pkl", "rb") as f:
                    adaptation_results[cond][idx, -(pwr + 1)] += np.mean(pickle.load(f)[seed][:num_points[cond]]) # Fill in results such that the result for 64 is in [0] and the result for 1 is in [6]
        elif(year == '24'):
            for pwr in range(0, 7):
                with open(f"{dietcorpDir}transformer{year}_holdout_cond{cond}_seed_{seed}/transformer{year}_holdout_cond{cond}_diet{2**pwr}corp_results_all_days.pkl", "rb") as f:
                    adaptation_results[cond][idx, -(pwr + 1)] = pickle.load(f)[seed] # Fill in results such that the result for 64 is in [0] and the reuslt for 1 is in [6]
        
    # Calculate the means and sems across seeds
    dietcorp_results[cond] *= 100 # Convert into percentages
    dietcorp_means[cond] = np.mean(dietcorp_results[cond], axis=0) # Takes average across seeds
    dietcorp_sems[cond] = np.std(dietcorp_results[cond], axis=0)/np.sqrt(len(seedList[cond])) # Finds SEMs across seeds

    baseline_results[cond] *= 100 # Convert into percentages
    baseline_means[cond] = np.mean(baseline_results[cond], axis=0) # Takes average across seeds
    baseline_sems[cond] = np.std(baseline_results[cond], axis=0)/np.sqrt(len(seedList[cond])) # Finds SEMs across seeds


    adaptation_results[cond] *= 100 # Convert into percentages
    adaptation_means[cond] = np.mean(adaptation_results[cond], axis=0) # Takes average across seeds
    adaptation_sems[cond] = np.std(adaptation_results[cond], axis=0)/np.sqrt(len(seedList[cond])) # Finds SEMs across seeds

# From Jesse's plotting code (good sizes for papers) with some modifications
mpl.rcParams['font.family'] = 'Arial'
mpl.rcParams['font.size'] = 8
mpl.rcParams['axes.titlesize'] = 10 if year=='24' else 7.5
mpl.rcParams['axes.titleweight'] = 'bold'
mpl.rcParams['figure.titlesize'] = 10
mpl.rcParams['figure.titleweight'] = 'bold'
mpl.rcParams['axes.labelsize'] = 8
mpl.rcParams['legend.fontsize'] = 6
mpl.rcParams['xtick.labelsize'] = 8 if year=='24' else 5.5
mpl.rcParams['ytick.labelsize'] = 8 if year=='24' else 5.5
mpl.rcParams['pdf.fonttype'] = 42 # May not need, is to unsure text is saved as text in PDFs

# Turn off top and left lines of plot frame
mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['axes.spines.top'] = False

fig = plt.figure(figsize=(5.5, 1.75))

if(year == '24'):
    holdout_ax = fig.subplots(1,3)
elif(year == '25'):
    grid = GridSpec(1, 3, figure=fig, width_ratios=[5, 5, 4], height_ratios=[1])
    holdout_ax = []
    holdout_ax.append(fig.add_subplot(grid[0, 0]))
    holdout_ax.append(fig.add_subplot(grid[0, 1]))
    holdout_ax.append(fig.add_subplot(grid[0, 2]))

fig.set_constrained_layout(True)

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

# Code from Copilot to generate just a circle icon for the legend instead of one with a line through it (modified for my plot)
cond0_handle = Line2D([0], [0], 
                       color='white',      # line color (hidden by marker)
                       marker='o',         # circle marker
                       markerfacecolor=dietcorp_color,  # fill color
                       markersize=7,      # size of the circle
                       linestyle='none')   # no line

cond1_handle = Line2D([0], [0], 
                       color='white',      # line color (hidden by marker)
                       marker='o',         # circle marker
                       markerfacecolor="#579140",  # fill color
                       markersize=7,      # size of the circle
                       linestyle='none')   # no line

xvals = {0: range(1, 6), 1: range(1,9), 2: range(1, 13), 3: range(1, 16), 5: range(1, 13), 6: range(1, 16), 'adaptations': range(1, 8)}
yvals = {0: [20, 25, 30, 35], 1: [25, 35, 45, 55, 65], 2: [10, 25, 40, 55, 70, 85, 100], 3: [10, 25, 40, 55, 70, 85, 100],
         5: [0, 10, 30, 50, 70, 90], 6: [0, 10, 30, 50, 70, 90], 'adaptations24': [25, 35, 45], 'adaptations25': [40, 50, 60, 70, 80]}
labels = {0: ['5', '13', '19', '28', '30'], 1: ['5', '12', '21', '28', '34', '40', '49', '51'], 
          2: ['5', '7', '19', '20', '33', '35', '42', '49', '54', '56', '63', '75'],
          3: ['2', '7', '9', '14', '16', '28', '29', '42', '44', '51', '58', '63', '65', '72', '84'],
          5: ['5', '7', '19', '20', '33', '35', '42', '49', '54', '56', '63', '75'],
          6: ['2', '7', '9', '14', '16', '28', '29', '42', '44', '51', '58', '63', '65', '72', '84'],
          'adaptations': ['64', '32', '16', '8', '4', '2', '1']}
ylims = {0: [20, 35], 1: [24, 70], 2: [10, 105], 3: [10, 105], 5: [0, 100], 6: [0, 100], 'adaptations24': [20, 53], 'adaptations25': [40, 80]}


for idx, cond in enumerate(condList):
    holdout_ax[idx].plot(xvals[cond], baseline_means[cond], color=baseline_color, marker='o', markersize=3, linewidth=1)
    holdout_ax[idx].fill_between(xvals[cond], baseline_means[cond]-baseline_sems[cond], baseline_means[cond]+baseline_sems[cond], color=baseline_sem_color)
    holdout_ax[idx].plot(xvals[cond], dietcorp_means[cond], color=dietcorp_color, marker='o', markersize=3, linewidth=1)
    holdout_ax[idx].fill_between(xvals[cond], dietcorp_means[cond]-dietcorp_sems[cond], dietcorp_means[cond] + dietcorp_sems[cond], color=dietcorp_sem_color)
    holdout_ax[idx].set_xticks(ticks=xvals[cond], labels=labels[cond])
    holdout_ax[idx].set_yticks(ticks=yvals[cond])
    holdout_ax[idx].set_ylim(ylims[cond])
    holdout_ax[idx].tick_params(axis='both', which='both', length=0) # Turn off tick marks

    holdout_ax[idx].set_xlabel("Days since last training day")

    # Change spine thickness
    holdout_ax[idx].spines['left'].set_linewidth(0.8)
    holdout_ax[idx].spines['bottom'].set_linewidth(0.8)

    # For the third plot (that both conditions are plotted on)
    holdout_ax[2].plot(xvals['adaptations'], adaptation_means[cond], color=dietcorp_color if idx == 0 or year=='24' else "#579140", marker='o', markersize=3, linewidth=1, label=f"{cond}")
    holdout_ax[2].fill_between(xvals['adaptations'], adaptation_means[cond]-adaptation_sems[cond], adaptation_means[cond]+adaptation_sems[cond], color=dietcorp_sem_color if idx == 0 or year=='24' else "#8BB279")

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
holdout_ax[2].set_yticks(ticks=yvals[f"adaptations{year}"])
holdout_ax[2].set_ylim(ylims[f"adaptations{year}"])
holdout_ax[2].tick_params(axis='both', which='both', length=0) # Turn off tick marks
holdout_ax[2].set_xlabel("Number of augmentations")
holdout_ax[2].spines['left'].set_linewidth(0.8)
holdout_ax[2].spines['bottom'].set_linewidth(0.8)

# Final year-specific modifications
if(year == '24'):
    holdout_ax[0].text(1, ylims[condList[0]][1], "5 held-out days")
    holdout_ax[1].text(1, ylims[condList[1]][1], "8 held-out days") 

    holdout_ax[2].plot(xvals['adaptations'], 27*np.ones(len(xvals['adaptations'])), color=baseline_color, linestyle='dashed', linewidth=1)
    holdout_ax[2].plot(xvals['adaptations'], 50*np.ones(len(xvals['adaptations'])), color=baseline_color, linestyle='dashed', linewidth=1)

    holdout_ax[2].text(1.5, 24, "5 held-out days")
    holdout_ax[2].text(1.5, 47, "8 held-out days")

if(year == '25'):
    holdout_ax[0].text(1, ylims[condList[0]][1], "15 training days")
    holdout_ax[1].text(1, ylims[condList[1]][1], "12 training days") 

    holdout_ax[2].legend([cond0_handle, cond1_handle], 
                       ['15 training days', '12 training days'], 
                       ncols=1, 
                       loc='lower center',
                       bbox_to_anchor=(0.5, 0.9),
                       frameon=False)  
     

plt.show()

if(saveFig == True):
    fig.savefig(f"./pyversions/Figures/figure2_conds{condList[0]}&{condList[1]}.pdf")

