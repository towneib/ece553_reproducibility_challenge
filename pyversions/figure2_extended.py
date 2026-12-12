import pickle
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


baseDir = '/home/towneib/ece553_reproducibility_challenge/results/'

year = '25'

dietcorpDir = baseDir + f"dietcorp_{year}/"
baselineDir = baseDir + f"baseline_{year}/"

plotType = 0 # 0 for normal baseline/dietcorp comparison, 1 for comparing number of adaptations
plotSeparate = True
saveFig = True

dayStop = 12

plotSquare = False

seedList = {2: [0, 6],
            3: [0, 7, 8],
            5: [0, 6],
            6: [0, 6] }

if year == '24':
    condList = [0, 1] # Condition 0 and 1 are the '24 data

elif year == '25':
    condList = [5] # Condition 2 and 3 are the '25 data
else:
    print("INVALID YEAR")
    exit()

num_points = {0: 5,
              1: 8,
              2: 30,
              3: 33,
              5: 30,
              6: 33} # The number of evaluation days by condition -> Just recreating the 2024 data in this figure with a small extension

# Set up np.array to hold results based on condition
dietcorp_results = {cond: None for cond in condList}
baseline_results = {cond: None for cond in condList}
adaptation_results = {pwr: {cond: None for cond in condList} for pwr in range(0, 7)}

dietcorp_means = {cond: np.zeros(num_points[cond]) for cond in condList}
dietcorp_sems = {cond: np.zeros(num_points[cond]) for cond in condList}

baseline_means = {cond: np.zeros(num_points[cond]) for cond in condList}
baseline_sems = {cond: np.zeros(num_points[cond]) for cond in condList}

adaptation_means = {pwr: {cond: None for cond in condList} for pwr in range(0, 7)}
adaptation_sems = {pwr: {cond: None for cond in condList} for pwr in range(0, 7)}

# Just plotting dietcorp with 64 augmentations for the dietcorp vs baseline plots like in the original paper
for cond in condList:
    dietcorp_results[cond] = np.zeros((len(seedList[cond]), num_points[cond])) # Array is number of seeds x number of eval days
    baseline_results[cond] = np.zeros_like(dietcorp_results[cond])
    for pwr in range(0, 7):
        adaptation_results[pwr][cond] = np.zeros((len(seedList[cond]), num_points[cond]))
    for idx, seed in enumerate(seedList[cond]):
        if(plotType == 0):    
            with open(f"{dietcorpDir}transformer{year}_holdout_cond{cond}_seed_{seed}/transformer{year}_holdout_cond{cond}_diet64corp_results.pkl", "rb") as f:
                dietcorp_results[cond][idx, :] = pickle.load(f)[seed][:num_points[cond]]
            with open(f"{baselineDir}transformer{year}_holdout_cond{cond}_seed_{seed}/transformer{year}_holdout_cond{cond}_baseline_results.pkl", "rb") as f:
                baseline_results[cond][idx, :] = pickle.load(f)[seed][:num_points[cond]]
        elif(plotType == 1):
            for pwr in range(0, 7):
                with open(f"{dietcorpDir}transformer{year}_holdout_cond{cond}_seed_{seed}/transformer{year}_holdout_cond{cond}_diet{2**pwr}corp_results.pkl", "rb") as f:
                    adaptation_results[pwr][cond][idx, :] = pickle.load(f)[seed][:num_points[cond]] # Fill in results such that the result for 64 is in [0] and the result for 1 is in [6]
                
    # Calculate the means and sems across seeds
    dietcorp_results[cond] *= 100 # Convert into percentages
    dietcorp_means[cond] = np.mean(dietcorp_results[cond], axis=0) # Takes average across seeds
    dietcorp_sems[cond] = np.std(dietcorp_results[cond], axis=0)/np.sqrt(len(seedList[cond])) # Finds SEMs across seeds

    baseline_results[cond] *= 100 # Convert into percentages
    baseline_means[cond] = np.mean(baseline_results[cond], axis=0) # Takes average across seeds
    baseline_sems[cond] = np.std(baseline_results[cond], axis=0)/np.sqrt(len(seedList[cond])) # Finds SEMs across seeds

    for pwr in range(0, 7):
        adaptation_results[pwr][cond] *= 100 # Convert into percentages
        adaptation_means[pwr][cond] = np.mean(adaptation_results[pwr][cond], axis=0) # Takes average across seeds
        adaptation_sems[pwr][cond] = np.std(adaptation_results[pwr][cond], axis=0)/np.sqrt(len(seedList[cond])) # Finds SEMs across seeds

# From Jesse's plotting code (good sizes for papers) with some modifications
mpl.rcParams['font.family'] = 'Arial'
mpl.rcParams['font.size'] = 8
mpl.rcParams['axes.titlesize'] = 10
mpl.rcParams['axes.titleweight'] = 'bold'
mpl.rcParams['figure.titlesize'] = 10
mpl.rcParams['figure.titleweight'] = 'bold'
mpl.rcParams['axes.labelsize'] = 8
mpl.rcParams['legend.fontsize'] = 6
mpl.rcParams['xtick.labelsize'] = 8 if year=='24' else 6.5
mpl.rcParams['ytick.labelsize'] = 8 if year=='24' else 6.5
mpl.rcParams['pdf.fonttype'] = 42 # May not need, is to unsure text is saved as text in PDFs

# Turn off top and left lines of plot frame
mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['axes.spines.top'] = False

if(plotSeparate == False or (plotSeparate == True and plotSquare == True)):
    fig = plt.figure(figsize=(5.5, 3.5), layout="constrained")
elif(plotSeparate == True and len(condList) == 1):
    fig = plt.figure(figsize=(5.5, 1.75), layout="constrained")
else:
    fig = plt.figure(figsize=(11, 3.5), layout="constrained")

holdout_ax = fig.subplots(len(condList)) if plotSeparate == False else fig.subplots(2, 2) if plotSeparate == True and plotSquare == True else fig.subplots(len(condList), max(len(seedList[cond]) for cond in condList))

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

dummy_handle = Line2D([0], [0], 
                       color='white',      # line color (hidden by marker)
                       marker='o',         # circle marker
                       markerfacecolor='white',  # fill color
                       markersize=7,      # size of the circle
                       linestyle='none')   # no line


xvals = {0: range(1, 6), 1: range(1,9), 2: range(1, 31), 3: range(1, 34), 5: range(1, 31), 6: range(1, 34), 'adaptations': range(1, 8)}
yvals = {0: [20, 25, 30, 35], 1: [25, 35, 45, 55, 65], 2: [0, 20, 40, 60, 80, 100], 3: [0, 20, 40, 60, 80, 100],
         5: [0, 20, 40, 60, 80, 100], 6:  [0, 20, 40, 60, 80, 100], 'adaptations24': [25, 35, 45], 'adaptations25': [0, 20, 40, 60, 80]}
labels = {0: ['5', '13', '19', '28', '30'], 1: ['5', '12', '21', '28', '34', '40', '49', '51'], 
          2: ['5', '7', '19', '20', '33', '35', '42', '49', '54', '56', '63', '75', '133', '139', '144', '151', '153', '192', '195', '207', '242', '277', '279', '286', '452', '454', '515', '517', '531', '545'],
          3: ['2', '7', '9', '14', '16', '28', '29', '42', '44', '51', '58', '63', '65', '72', '84', '142', '148', '153', '160', '162', '201', '204', '216', '251', '286', '288', '295', '461', '463', '524', '526', '540', '554'],
          5: ['5', '7', '19', '20', '33', '35', '42', '49', '54', '56', '63', '75', '133', '139', '144', '151', '153', '192', '195', '207', '242', '277', '279', '286', '452', '454', '515', '517', '531', '545'],
          6: ['2', '7', '9', '14', '16', '28', '29', '42', '44', '51', '58', '63', '65', '72', '84', '142', '148', '153', '160', '162', '201', '204', '216', '251', '286', '288', '295', '461', '463', '524', '526', '540', '554'],
          'adaptations': ['64', '32', '16', '8', '4', '2', '1']}
ylims = {0: [20, 35], 1: [24, 70], 2: [0, 105], 3: [0, 105], 5: [0, 105], 6: [0, 105], 'adaptations24': [20, 53], 'adaptations25': [0, 100]}


if(plotType == 0):
    for idx, cond in enumerate(condList):
        if(plotSeparate == True):
            for seedIdx, seed in enumerate(seedList[cond]):
                if(len(condList) == 1):
                        if(plotSquare == True):
           
                            holdout_ax[seedIdx//2, seedIdx%2].plot(xvals[cond][:dayStop], baseline_results[cond][seedIdx, :dayStop], color=baseline_color, marker='o', markersize=3, linewidth=1)
                            #holdout_ax[idx, seedIdx].fill_between(xvals[cond], baseline_means[cond]-baseline_sems[cond], baseline_means[cond]+baseline_sems[cond], color=baseline_sem_color)
                            holdout_ax[seedIdx//2, seedIdx%2].plot(xvals[cond][:dayStop], dietcorp_results[cond][seedIdx, :dayStop], color=dietcorp_color, marker='o', markersize=3, linewidth=1)
                            #holdout_ax[idx, seedIdx].fill_between(xvals[cond], dietcorp_means[cond]-dietcorp_sems[cond], dietcorp_means[cond] + dietcorp_sems[cond], color=dietcorp_sem_color)
                            holdout_ax[seedIdx//2, seedIdx%2].set_xticks(ticks=xvals[cond][:dayStop], labels=labels[cond][:dayStop])
                            holdout_ax[seedIdx//2, seedIdx%2].set_yticks(ticks=yvals[cond][:dayStop])
                            holdout_ax[seedIdx//2, seedIdx%2].set_ylim((ylims[cond][0], ylims[cond][1]+5))
                            holdout_ax[seedIdx//2, seedIdx%2].tick_params(axis='both', which='both', length=0) # Turn off tick marks
        
                            # Change spine thickness
                            holdout_ax[seedIdx//2, seedIdx%2].spines['left'].set_linewidth(0.8)
                            holdout_ax[seedIdx//2, seedIdx%2].spines['bottom'].set_linewidth(0.8)

                            if(seedIdx%2 == 0):
                                holdout_ax[seedIdx//2, seedIdx%2].set_ylabel("Word error rate (%)")
        
                            # Plot vertical lines to mark when big jumps in time occur
                            # holdout_ax[seedIdx//2, seedIdx%2].plot(np.array([12.5, 12.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
                            # holdout_ax[seedIdx//2, seedIdx%2].plot(np.array([17.5, 17.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
                            # holdout_ax[seedIdx//2, seedIdx%2].plot(np.array([24.4, 24.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
                            # holdout_ax[seedIdx//2, seedIdx%2].plot(np.array([26.5, 26.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
        
                            holdout_ax[seedIdx//2, seedIdx%2].set_xlim([0.5, dayStop + 0.5])
                            holdout_ax[seedIdx//2, seedIdx%2].text(1, ylims[condList[0]][1]-10, f"Seed {seed}")
                            holdout_ax[seedIdx//2, seedIdx%2].text(1, ylims[condList[0]][1]+10, f"")
                        else:
                            holdout_ax[seedIdx].plot(xvals[cond][:dayStop], baseline_results[cond][seedIdx, :dayStop], color=baseline_color, marker='o', markersize=3, linewidth=1)
                            #holdout_ax[idx, seedIdx].fill_between(xvals[cond], baseline_means[cond]-baseline_sems[cond], baseline_means[cond]+baseline_sems[cond], color=baseline_sem_color)
                            holdout_ax[seedIdx].plot(xvals[cond][:dayStop], dietcorp_results[cond][seedIdx, :dayStop], color=dietcorp_color, marker='o', markersize=3, linewidth=1)
                            #holdout_ax[idx, seedIdx].fill_between(xvals[cond], dietcorp_means[cond]-dietcorp_sems[cond], dietcorp_means[cond] + dietcorp_sems[cond], color=dietcorp_sem_color)
                            holdout_ax[seedIdx].set_xticks(ticks=xvals[cond][:dayStop], labels=labels[cond][:dayStop])
                            holdout_ax[seedIdx].set_yticks(ticks=yvals[cond][:dayStop])
                            holdout_ax[seedIdx].set_ylim((ylims[cond][0], ylims[cond][1]+5))
                            holdout_ax[seedIdx].tick_params(axis='both', which='both', length=0) # Turn off tick marks
                            holdout_ax[seedIdx].set_xlim([0.5, dayStop + 0.5])
                            # Change spine thickness
                            holdout_ax[seedIdx].spines['left'].set_linewidth(0.8)
                            holdout_ax[seedIdx].spines['bottom'].set_linewidth(0.8)

                            if(seedIdx == 0):
                                holdout_ax[seedIdx].set_ylabel("Word error rate (%)")
        
                            # Plot vertical lines to mark when big jumps in time occur
                            if(dayStop > 12):
                                holdout_ax[seedIdx].plot(np.array([12.5, 12.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
                                holdout_ax[seedIdx].plot(np.array([17.5, 17.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
                                holdout_ax[seedIdx].plot(np.array([24.4, 24.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
                                holdout_ax[seedIdx].plot(np.array([26.5, 26.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
        
                            holdout_ax[seedIdx].text(1, ylims[condList[0]][1]-10, f"Seed {seed}")
                            holdout_ax[seedIdx].text(1, ylims[condList[0]][1]+10, f"")
                else:
                    holdout_ax[idx, seedIdx].plot(xvals[cond], baseline_results[cond][seedIdx, :], color=baseline_color, marker='o', markersize=3, linewidth=1)
                    #holdout_ax[idx, seedIdx].fill_between(xvals[cond], baseline_means[cond]-baseline_sems[cond], baseline_means[cond]+baseline_sems[cond], color=baseline_sem_color)
                    holdout_ax[idx, seedIdx].plot(xvals[cond], dietcorp_results[cond][seedIdx, :], color=dietcorp_color, marker='o', markersize=3, linewidth=1)
                    #holdout_ax[idx, seedIdx].fill_between(xvals[cond], dietcorp_means[cond]-dietcorp_sems[cond], dietcorp_means[cond] + dietcorp_sems[cond], color=dietcorp_sem_color)
                    holdout_ax[idx, seedIdx].set_xticks(ticks=xvals[cond], labels=labels[cond])
                    holdout_ax[idx, seedIdx].set_yticks(ticks=yvals[cond])
                    holdout_ax[idx, seedIdx].set_ylim(ylims[cond])
                    holdout_ax[idx, seedIdx].tick_params(axis='both', which='both', length=0) # Turn off tick marks

                    # Change spine thickness
                    holdout_ax[idx, seedIdx].spines['left'].set_linewidth(0.8)
                    holdout_ax[idx, seedIdx].spines['bottom'].set_linewidth(0.8)

                    holdout_ax[idx, seedIdx].set_ylabel("Word error rate (%)")

                    # Plot vertical lines to mark when big jumps in time occur
                    holdout_ax[idx, seedIdx].plot(np.array([12.5, 12.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
                    holdout_ax[idx, seedIdx].plot(np.array([17.5, 17.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
                    holdout_ax[idx, seedIdx].plot(np.array([24.4, 24.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
                    holdout_ax[idx, seedIdx].plot(np.array([26.5, 26.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)

                    holdout_ax[idx, seedIdx].set_xlim([0.5, num_points[cond]+1])
                    holdout_ax[idx, seedIdx].text(1, ylims[condList[0]][1], f"d6v and v6v_cond{cond}_seed{seed}" if cond == 2 or cond == 3 else f"All arrays cond{cond}_seed{seed}")
        else:
            holdout_ax[idx].plot(xvals[cond], baseline_means[cond], color=baseline_color, marker='o', markersize=3, linewidth=1)
            holdout_ax[idx].fill_between(xvals[cond], baseline_means[cond]-baseline_sems[cond], baseline_means[cond]+baseline_sems[cond], color=baseline_sem_color)
            holdout_ax[idx].plot(xvals[cond], dietcorp_means[cond], color=dietcorp_color, marker='o', markersize=3, linewidth=1)
            holdout_ax[idx].fill_between(xvals[cond], dietcorp_means[cond]-dietcorp_sems[cond], dietcorp_means[cond] + dietcorp_sems[cond], color=dietcorp_sem_color)
            holdout_ax[idx].set_xticks(ticks=xvals[cond], labels=labels[cond])
            holdout_ax[idx].set_yticks(ticks=yvals[cond])
            holdout_ax[idx].set_ylim(ylims[cond])
            holdout_ax[idx].tick_params(axis='both', which='both', length=0) # Turn off tick marks

            # Change spine thickness
            holdout_ax[idx].spines['left'].set_linewidth(0.8)
            holdout_ax[idx].spines['bottom'].set_linewidth(0.8)

            holdout_ax[idx].set_ylabel("Word error rate (%)")

            # Plot vertical lines to mark when big jumps in time occur
            holdout_ax[idx, seedIdx].plot(np.array([12.5, 12.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
            holdout_ax[idx, seedIdx].plot(np.array([17.5, 17.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
            holdout_ax[idx, seedIdx].plot(np.array([24.4, 24.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)
            holdout_ax[idx, seedIdx].plot(np.array([26.5, 26.5]) + (3 if cond == 3 or cond == 6 else 0),[0, 105], color='black', linestyle='--', linewidth=1)

            holdout_ax[idx].set_xlim([0.5, num_points[cond]+1])
    
    # Plotting the legend
    if(plotSeparate == True):
        if(len(condList) == 1):
            if(plotSquare == True):
                legend_ax = fig.add_axes([0, 0.95, 1, 0.05]) 
                legend_ax.legend([baseline_handle, dummy_handle, dietcorp_handle], 
                                ['No Adaptation', '    ', 'DietCORP'], 
                                ncols=3, 
                                loc='center',
                                frameon=False,
                                fontsize=8)  
                legend_ax.axis('off')
            else:
                legend_ax = fig.add_axes([0, 0.93, 1, 0.05]) 
                legend_ax.legend([baseline_handle, dummy_handle, dietcorp_handle], 
                                ['No Adaptation', '    ', 'DietCORP'], 
                                ncols=3, 
                                loc='center',
                                frameon=False,
                                fontsize=8)  
                legend_ax.axis('off')
        else:
            holdout_ax[0, 0].legend([baseline_handle, dietcorp_handle], 
                                            ['No Adaptation', 'DietCORP'], 
                                            ncols=2, 
                                            loc='lower center',
                                            bbox_to_anchor=(0.5, 1.05),
                                            frameon=False)  
    else:
        holdout_ax[0].legend([baseline_handle, dietcorp_handle], 
                            ['No Adaptation', 'DietCORP'], 
                            ncols=2, 
                            loc='lower center',
                            bbox_to_anchor=(0.5, 1.05),
                            frameon=False)  

elif(plotType == 1):
    for idx, cond in enumerate(condList):

        if(plotSeparate == True):
            for seedIdx, seed in enumerate(seedList[cond]):
                for pwr in range(0, 7):
                    holdout_ax[idx, seedIdx].plot(xvals[cond][:15], adaptation_results[pwr][cond][seedIdx, :15], marker='o', markersize=3, linewidth=1, label=f"{2**pwr}")
                
                holdout_ax[idx, seedIdx].text(1, ylims[condList[0]][1], f"d6v and v6v_cond{cond}_seed{seed}" if cond == 2 else f"All arrays cond{5}_seed{seed}")

                holdout_ax[idx, seedIdx].set_xticks(ticks=xvals[cond][:15], labels=labels[cond][:15])
                holdout_ax[idx, seedIdx].set_yticks(ticks=yvals[cond])
                holdout_ax[idx, seedIdx].set_ylim(ylims[cond])
                holdout_ax[idx, seedIdx].tick_params(axis='both', which='both', length=0) # Turn off tick marks
            
                # Change spine thickness
                holdout_ax[idx, seedIdx].spines['left'].set_linewidth(0.8)
                holdout_ax[idx, seedIdx].spines['bottom'].set_linewidth(0.8)

                holdout_ax[idx, seedIdx].set_ylabel("Word error rate (%)")

                # Plot vertical lines to mark when big jumps in time occur
                holdout_ax[idx, seedIdx].plot([12.5, 12.5],[0, 105], color='black', linestyle='--', linewidth=1)

                holdout_ax[idx, seedIdx].set_xlim([0.5, 15.5])
        else:
            # For ax 2 and 3
            for pwr in range(0, 7):
                holdout_ax[idx].plot(xvals[cond][:15], adaptation_means[pwr][cond][:15], marker='o', markersize=3, linewidth=1, label=f"{2**pwr}")
        
            holdout_ax[idx].set_xticks(ticks=xvals[cond][:15], labels=labels[cond][:15])
            holdout_ax[idx].set_yticks(ticks=yvals[cond])
            holdout_ax[idx].set_ylim(ylims[cond])
            holdout_ax[idx].tick_params(axis='both', which='both', length=0) # Turn off tick marks
        
            # Change spine thickness
            holdout_ax[idx].spines['left'].set_linewidth(0.8)
            holdout_ax[idx].spines['bottom'].set_linewidth(0.8)

            holdout_ax[idx].set_ylabel("Word error rate (%)")

            # Plot vertical lines to mark when big jumps in time occur
            holdout_ax[idx].plot([12.5, 12.5],[0, 105], color='black', linestyle='--', linewidth=1)

            holdout_ax[idx].set_xlim([0.5, 15.5])


if(plotSeparate == False):
    holdout_ax[0].legend(ncols=7, loc='lower center', bbox_to_anchor=(0.5, 1.05), frameon=False)
    holdout_ax[1].set_xlabel("Days since last training day")
    holdout_ax[0].text(1, ylims[condList[0]][1], "d6v and v6v")
    holdout_ax[1].text(1, ylims[condList[1]][1], "All arrays")  
elif(plotSeparate == True and plotType == 1):
    holdout_ax[0, 0].legend(ncols=7, loc='lower center', bbox_to_anchor=(0.5, 1.05), frameon=False)
    for idx, seed in enumerate(seedList):
        holdout_ax[1, idx].set_xlabel("Days since last training day")
elif(plotSeparate == True and plotType == 0):
    for i in range(0, len(holdout_ax)) if len(condList) == 1 and plotSquare == False else range(0, len(holdout_ax[0])):
        if(len(condList) == 1):
            if(plotSquare == True):
                holdout_ax[1, i].set_xlabel("Days since last training day")
            else:
                holdout_ax[i].set_xlabel("Days since last training day")
        else:
            holdout_ax[1, i].set_xlabel("Days since last training day")

       

plt.show()
if(saveFig == True):
    #fig.savefig(f"./pyversions/Figures/figure2_conds{condList[0]}&{condList[1]}_type{plotType}_plotSeparate={plotSeparate}_extended.pdf")
    #fig.savefig(f"./pyversions/Figures/figure2_cond2_type{plotType}_plotSeparate={plotSeparate}_plotSquare={plotSquare}_extended.pdf")
    fig.savefig(f"./pyversions/Figures/figure2_cond5_twoseeds.pdf")

