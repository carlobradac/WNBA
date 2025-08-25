# -*- coding: utf-8 -*-
"""
Created on Sat Aug  2 11:36:31 2025

@author: carlo
"""

import pandas as pd
import numpy as np
import shap
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# === Load the data ===
file_path = 'WNBA_General_1997-2024.csv'
df = pd.read_csv(file_path)

# === Select relevant features and target ===
features = ['FGM', 'FTM', '3PM', 'OREB', 'DREB', 'AST', 'STL', 'BLK', 'TOV', 'PF']
target = 'PTS'

# === Store SHAP and weight fractions per team ===
team_contributions = []

# === Process each team individually ===
for team in df['TEAM'].unique():
    team_df = df[df['TEAM'] == team].dropna(subset=features + [target])

    # Skip teams with too little data
    if len(team_df) < 10: #set to <3 for 2021-2024 season
        print(f"Skipping {team}: Not enough data.")
        continue

    X = team_df[features]
    y = team_df[target]

    # === Train/test split ===
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # === Fit model ===
    model = LinearRegression()
    model.fit(X_train, y_train)

    # === SHAP analysis ===
    explainer = shap.Explainer(model, X_train)
    shap_values = explainer(X_test)

    # === Compute fractional SHAP values ===
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    total_shap = mean_abs_shap.sum()

    shap_fraction = {
        'TEAM': team,
        'FGM_SHAP': mean_abs_shap[features.index('FGM')] / total_shap,
        'FTM_SHAP': mean_abs_shap[features.index('FTM')] / total_shap,
        '3PM_SHAP': mean_abs_shap[features.index('3PM')] / total_shap
    }

    # === Compute fractional weights ===
    abs_weights = np.abs(model.coef_)
    total_weight = abs_weights.sum()
    print('total_weight', total_weight)
    weight_fraction = {
        'FGM_WEIGHT': abs_weights[features.index('FGM')] / total_weight,
        'FTM_WEIGHT': abs_weights[features.index('FTM')] / total_weight,
        '3PM_WEIGHT': abs_weights[features.index('3PM')] / total_weight
    }
    print('Weight', weight_fraction)
    team_contributions.append({'TEAM': team, **shap_fraction, **weight_fraction})
    print(f"Processed team: {team}")

# === Save summary to CSV ===
summary_df = pd.DataFrame(team_contributions)
summary_df.to_csv("Team_SHAP_and_Weight_Contributions_" + file_path + ".csv", index=False)
print(summary_df)

# === Plot SHAP and weight contributions side-by-side for a given metric ===
def plot_dual_contributions(df, metric, title):
    shap_col = f"{metric}_SHAP"
    weight_col = f"{metric}_WEIGHT"
    
    df_sorted = df.sort_values(by='TEAM', ascending=False)
    teams = df_sorted['TEAM']
    x_shap = df_sorted[shap_col].values
    x_weight = df_sorted[weight_col].values
    
    # Control spacing between each pair of bars
    bar_width=0.7
    group_spacing=1.6
    y = np.arange(len(teams)) * group_spacing

    #plt.figure(figsize=(11.55, 8)) #for 2021-2024 results
    plt.figure(figsize=(12, 8)) #for 1997-2024 results
    bars_shap = plt.barh(y - bar_width / 2, x_shap, height=bar_width, label='SHAP Fraction', edgecolor='rebeccapurple', facecolor='none', hatch='///')
    bars_weight = plt.barh(y + bar_width / 2, x_weight, height=bar_width, label='Weight Fraction', color='rebeccapurple')

    plt.yticks(y, teams, fontsize=16)
    plt.xticks(np.arange(0, 0.9, 0.1), fontsize=16)
    plt.xlabel('Fractional Contribution', fontsize=16)
    plt.title(title, fontsize=16)
    plt.legend()
    plt.tight_layout()
    plt.xlim(0, 0.8)

    # Add numeric labels to each bar
    for bar in bars_shap:
        width = bar.get_width()
        plt.text(width + 0.01, bar.get_y() + bar.get_height() / 2, f'{width:.2f}', va='center', fontsize=12)

    for bar in bars_weight:
        width = bar.get_width()
        plt.text(width + 0.01, bar.get_y() + bar.get_height() / 2, f'{width:.2f}', va='center', fontsize=12)

    plt.show()

# === Plot for each of the three metrics ===
plot_dual_contributions(summary_df, 'FGM', 'Fractional Weight and SHAP Contributions: FGM, 1997-2024')
plot_dual_contributions(summary_df, 'FTM', 'Fractional Weight and SHAP Contributions: FTM, 1997-2024')
plot_dual_contributions(summary_df, '3PM', 'Fractional Weight and SHAP Contributions: 3PM, 1997-2024')
