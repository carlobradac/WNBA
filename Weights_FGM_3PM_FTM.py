# -*- coding: utf-8 -*-
"""
Created on Sun Aug  3 11:22:27 2025

@author: carlo
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the CSV file
df = pd.read_csv("Weights_FGM_3PM_FTM_by_year_Women.csv")
#df = pd.read_csv("Weights_FGM_3PM_FTM_by_year_Men.csv")

# Define the periods and the features to plot
periods = df['PERIOD']
features = ['FGM', 'FTM', '3PM']
percentage_columns = ['FGM%', 'FTM%', '3PM%']
colors = ['rebeccapurple', 'm', 'plum']  # Women Colors
#colors = ['royalblue', 'deepskyblue', 'cyan']  # Men Colors

# Bar settings
bar_height = 0.9
spacing = 3
y = np.arange(len(periods)) * spacing

# Create the plot
plt.figure(figsize=(12, 6))

# Plot each bar group horizontally with labels and specific colors
for i, (feature, percent_col, color) in enumerate(zip(features, percentage_columns, colors)):
    bar_positions = y + i * bar_height
    bars = plt.barh(bar_positions, df[feature], height=bar_height, label=feature, color=color)

    # Add text annotations beside bars
    for j, bar in enumerate(bars):
        width = bar.get_width()
        percent_value = df[percent_col].iloc[j] * 100  # Convert from 0-1 to %
        plt.text(width + 0.05,                      # x-position
                 bar.get_y() + bar.get_height() / 2,  # y-position
                 f'{width:.2f} / {percent_value:.1f}%',
                 va='center', ha='left', fontsize=12)

# Final plot formatting
plt.yticks(y + bar_height, periods, fontsize=14)
plt.xticks(fontsize=14)
plt.ylabel("Time Period (years)", fontsize=14)
plt.xlabel("Feature weight / % Contribution", fontsize=14)
plt.title("Women - Feature weight / % Contribution, by Time Period: FGM, FTM, 3PM", fontsize=14)
#plt.title("Men - Feature weight / % Contribution, by Time Period: FGM, FTM, 3PM", fontsize=14)
plt.legend()
plt.tight_layout()
plt.grid(axis='x', linestyle='--', alpha=0.6)
plt.xlim(0, 25)

plt.show()