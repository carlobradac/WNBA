# -*- coding: utf-8 -*-
"""
Created on Tue Jun 24 15:47:02 2025

@author: carlo
"""

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score, RepeatedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import pandas as pd
import shap
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from statsmodels.stats.diagnostic import het_breuschpagan
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats import ttest_ind
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


def select_features_and_target(df):
    features = ['FG%', '3P%', 'FTA',
            'OREB', 'DREB', 'TOV', 'STL', 'BLK', 'BLKA', 'PF']
    
    target = 'WIN%'

    X = df[features]
    y = df[target]

    # Scale features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Correlation matrix
    corr_matrix = X.corr()

    return X_scaled, y, features, corr_matrix

def calculate_corr_matrix(corr_matrix):
    # Set up the matplotlib figure
    plt.figure(figsize=(12, 10))

    # Plot the heatmap
    sns.heatmap(corr_matrix, 
                annot=True,       # show correlation values
                fmt=".2f",        # format numbers
                cmap='coolwarm',  # color map
                center=0,         # center color at 0
                linewidths=0.5,   # lines between cells
                cbar_kws={"shrink": 0.75},  # colorbar size
                annot_kws={"size": 14})  # fontsize of numbers
    
    plt.title("Feature Correlation Heatmap", fontsize=16)
    plt.tight_layout()
    plt.show()

def WNBA_MFR_model_cv(X, y, features, k=5, n_repeats=10):
    """
    Performs repeated k-fold cross-validation for a multifeature linear regression model
    and reports mean and standard deviation of performance metrics.

    Parameters:
    - X: scaled feature matrix
    - y: target array
    - features: list of feature names
    - k: number of folds
    - n_repeats: number of repetitions of k-fold

    Returns:
    - model: LinearRegression
    """
    rkf = RepeatedKFold(n_splits=k, n_repeats=n_repeats, random_state=37)
    
    r2_list = []
    r2_adj_list = []
    mae_list = []
    mse_list = []

    p_features = X.shape[1]

    for train_index, test_index in rkf.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        r2_adj = 1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - p_features - 1)

        r2_list.append(r2)
        r2_adj_list.append(r2_adj)
        mae_list.append(mean_absolute_error(y_test, y_pred))
        mse_list.append(mean_squared_error(y_test, y_pred))

    print("\n=== Repeated Cross-Validation Results ===")
    print(f"R² Score: {np.mean(r2_list):.4f} ± {np.std(r2_list):.4f}")
    print(f"Adjusted R² Score: {np.mean(r2_adj_list):.4f} ± {np.std(r2_adj_list):.4f}")
    print(f"MAE: {np.mean(mae_list):.2f} ± {np.std(mae_list):.2f}")
    print(f"MSE: {np.mean(mse_list):.2f} ± {np.std(mse_list):.2f}")

    # Fit final model on full dataset
    final_model = LinearRegression()
    final_model.fit(X, y)

    print("\n=== Feature Coefficients (Full Model) ===")
    for name, coef in zip(features, final_model.coef_):
        print(f"{name}: {coef:.2f}")

    return final_model


def regression_diagnostics(X, y, feature_names=None, groups=None):
    """
    Diagnostics for linear regression.
      - Residuals vs Predicted (linearity/heteroscedasticity visual)
      - Breusch–Pagan test (homoscedasticity)
      - Cluster-robust summary & ICC if `groups` is provided
      - VIF for multicollinearity

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_features)
    y : array-like, shape (n_samples,)
    feature_names : list[str] or None
    groups : array-like or None
        Cluster labels (e.g., team identifiers) same length as y
    """
    # Ensure array shapes
    X = np.asarray(X)
    y = np.asarray(y).ravel()

    # === Fit scikit-learn model for predictions/residuals ===
    sk_model = LinearRegression()
    sk_model.fit(X, y)
    y_pred = sk_model.predict(X)
    residuals = y - y_pred

    # === Residuals vs Predicted ===
    plt.figure(figsize=(6, 4))
    plt.scatter(y_pred, residuals, alpha=0.7)
    plt.axhline(0, ls="--", c="r")
    plt.xlabel("Predicted values")
    plt.ylabel("Residuals")
    plt.title("Residuals vs Predicted (Linearity/Homoscedasticity)")
    plt.tight_layout()
    plt.show()

    # === Breusch–Pagan ===
    exog_bp = sm.add_constant(X, has_constant='add')
    lm, lm_p, fval, f_p = het_breuschpagan(residuals, exog_bp)
    print("\nBreusch–Pagan test:")
    print(f"  LM={lm:.4f}, p={lm_p:.4f} | F={fval:.4f}, p={f_p:.4f}")
    print("  → Evidence of heteroscedasticity." if lm_p < 0.05 else "  → No evidence against homoscedasticity.")

    # === Cluster-robust SEs + ICC (replaces Durbin–Watson for panel data) ===
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape[0] != y.shape[0]:
            raise ValueError("`groups` must have the same length as y/X.")

        # Statsmodels OLS with cluster-robust covariance
        exog_sm = sm.add_constant(X, has_constant='add')
        ols = sm.OLS(y, exog_sm).fit(cov_type="cluster", cov_kwds={"groups": groups})

        print("\nCluster-robust (by group) coefficient table:")
        # Build a compact table with robust SEs
        param_names = ["const"] + (feature_names if feature_names is not None else [f"x{i}" for i in range(X.shape[1])])
        for name, coef, se, p in zip(param_names, ols.params, ols.bse, ols.pvalues):
            print(f"  {name:<8}  coef={coef: .4f}  se={se: .4f}  p={p: .4f}")

        # --- Intra-cluster correlation of residuals (ICC) ---
        # One-way random effects ANOVA components
        # group means
        uniq, inv = np.unique(groups, return_inverse=True)
        G = len(uniq)
        N = len(residuals)
        n_i = np.bincount(inv)
        means_i = np.bincount(inv, weights=residuals) / n_i
        grand_mean = residuals.mean()

        # SS_between and SS_within
        ss_between = np.sum(n_i * (means_i - grand_mean) ** 2)
        ss_within = np.sum((residuals - means_i[inv]) ** 2)

        ms_between = ss_between / (G - 1) if G > 1 else np.nan
        ms_within  = ss_within  / (N - G) if N > G else np.nan
        k_bar = n_i.mean() if G > 0 else np.nan

        icc = (ms_between - ms_within) / (ms_between + (k_bar - 1) * ms_within) if np.isfinite(ms_between) and np.isfinite(ms_within) and k_bar > 1 else np.nan

        print("\nIntra-cluster correlation (ICC) of residuals:")
        print(f"  Groups={G}, avg group size={k_bar:.2f}")
        print(f"  ICC={icc:.4f}")
        if np.isnan(icc):
            print("  → ICC not defined (insufficient groups or degenerate variance).")
        elif icc > 0.10:
            print("  → Meaningful within-group dependence; cluster-robust SEs are appropriate.")
        else:
            print("  → Little within-group dependence.")

    return sk_model, residuals


def calculate_vif(X, features=None):
    """
    Calculate Variance Inflation Factor (VIF) for each feature.
    
    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Feature matrix
    feature_names : list of str, optional
        Feature names. If None, generic names are used.
    
    Returns
    -------
    pd.DataFrame
        Table with feature names and their VIF values.
    """
    # Add constant (intercept) for regression stability
    X_const = sm.add_constant(X)

    if features is None:
        features = [f"X{i}" for i in range(X.shape[1])]

    vif_data = pd.DataFrame({
        "Feature": features,
        "VIF": [variance_inflation_factor(X_const, i+1)  # +1 skips constant
                for i in range(X.shape[1])]
    })

    return vif_data


def WNBA_shap_analysis(model, X_scaled, features):
    """
    Performs SHAP value analysis for a linear regression model.
    Shows feature importance bar plot and beeswarm plot.
    Also prints the fractional contribution of each feature to the total SHAP value.

    Parameters:
    - model: trained LinearRegression model
    - X_scaled: scaled feature matrix (e.g. output of MinMaxScaler)
    - features: list of original feature names (before scaling)
    """
    # Create DataFrame from scaled features for SHAP compatibility
    X_df = pd.DataFrame(X_scaled, columns=features)

    # Use SHAP's LinearExplainer
    explainer = shap.Explainer(model, X_df)
    shap_values = explainer(X_df)

    # === Fractional SHAP Value Contributions ===
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    total_shap = mean_abs_shap.sum()

    print("\n=== Fractional SHAP Contributions ===")
    for feature, value in zip(features, mean_abs_shap):
        fraction = value / total_shap
        print(f"{feature}: {fraction:.4f}")

    # Feature importance bar plot
    plt.figure(figsize=(8, 6))
    shap.plots.bar(shap_values, show=False)
    plt.title("SHAP Feature Importance (Mean |Value|)")
    plt.show()

    # Beeswarm plot
    shap.summary_plot(shap_values, X_df, plot_size=(8, 6), show=False)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.xticks(np.arange(-0.25,0.3, 0.1))
    plt.xlabel('SHAP value', fontsize=16)
    plt.title("SHAP Beeswarm Plot for WNBA Features", fontsize=16)
    compare_fractional_shap_weights(model, shap_values, X_df, features)
    plt.show()
    
  
def compare_fractional_shap_weights(model, shap_values, X, features):
    """
    Compare fractional SHAP values vs fractional regression weights.
    
    Args:
        model: fitted regression model (e.g., LinearRegression)
        shap_values: SHAP values object from shap.Explainer
        X: DataFrame or array of input features
        features: list of feature names
    """
   
    # --- 1) Fractional SHAP values ---
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)  # mean abs shap per feature
    total_shap = mean_abs_shap.sum()
    frac_shap = mean_abs_shap / total_shap
    
    # --- 2) Fractional MFR weights ---
    abs_weights = np.abs(model.coef_)
    total_weights = abs_weights.sum()
    frac_weights = abs_weights / total_weights
        
    # --- 3) Sort by descending frac_shap ---
    sort_idx = np.argsort(frac_shap)   # negative for descending
    frac_shap = frac_shap[sort_idx]
    frac_weights = frac_weights[sort_idx]
    mean_abs_shap = mean_abs_shap[sort_idx]
    abs_weights = abs_weights[sort_idx]
    unsorted_features=features
    features = [features[i] for i in sort_idx]
    
    # --- 4) Horizontal bar plot ---
    n_features = len(features)
    spacing_factor = 12
    bar_width = 4.5
    bar_spacing = 0.3
    indices = np.arange(n_features) * spacing_factor
    
    plt.figure(figsize=(14, 6))

    # Bars with spacing
    offset = (bar_width + bar_spacing) / 2
    plt.barh(indices - offset, frac_shap, bar_width, label="Fractional SHAP",
             color='darkorchid', hatch=None)
    plt.barh(indices + offset, frac_weights, bar_width, label="Fractional Weights",
             color='orangered', hatch=None)

    # Add annotations (absolute and fractional values)
    for i, (fs, fw, shap_abs, weight_abs) in enumerate(zip(frac_shap, frac_weights, mean_abs_shap, abs_weights)):
        plt.text(fs + 0.002, indices[i] - offset,
                 f"{shap_abs:.2f} / {fs*100:.2f}%", va="center", fontsize=10)
        plt.text(fw + 0.002, indices[i] + offset,
                 f"{weight_abs:.2f} / {fw*100:.2f}%", va="center", fontsize=10)

    # Styling
    plt.yticks(indices, features)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xticks(np.arange(0,0.2, 0.02))
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.xlabel("Fraction of total contribution", fontsize=14)
    plt.title("Fractional SHAP vs Fractional Regression Weights", fontsize=14)
    plt.legend()
    plt.tight_layout()
    plt.show()
   
    plot_feature_weights(model, unsorted_features, sort_idx)
    
def plot_feature_weights(model, features, sort_idx):
    """
    Plots a horizontal bar chart of the model's feature coefficients (with sign).

    Parameters:
    - model: trained LinearRegression model
    - feature_names: list of feature names (matching model order)
    - sort_idx: optional array/list of indices specifying the order of features
    """
    
    # Get coefficients with sign
    coefs = model.coef_

    # If no sort_idx is given, sort by absolute value descending
    if sort_idx is None:
        sort_idx = np.argsort(np.abs(coefs))[::-1]

    # Reorder features and coefficients
    sorted_features = [features[i] for i in sort_idx]
    sorted_coefs = coefs[sort_idx]

    # Plot
    plt.figure(figsize=(8, 6))
    plt.barh(sorted_features, sorted_coefs, color=['lime' if c >= 0 else 'orange' for c in sorted_coefs])
    plt.xlim(-0.4, 0.4)
    plt.xlabel("Coefficient Value", fontsize=15)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.title("Feature Influence Based on Model Coefficients", fontsize=15)
    plt.axvline(0, color='black', linewidth=0.8)  # reference line at 0
    plt.tight_layout()
    plt.show()


def analyze_features_vs_win(df, features):
    """
    Compare features between winning and losing teams.
    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe containing WIN% and feature columns.
    features : list
        List of feature column names to analyze.
    """
    # Adjust WIN% threshold depending on your data scale
    if df['WIN%'].max() > 1:  
        win_threshold = 50   # percentage
    else:
        win_threshold = 0.5  # fraction
    
    # Split dataset
    winners = df[df['WIN%'] > win_threshold]
    losers = df[df['WIN%'] <= win_threshold]
    
    results = []
    for feature in features:
        # Compute averages
        avg_winners = winners[feature].mean()
        avg_losers = losers[feature].mean()
        relative_diff=100*abs(avg_winners-avg_losers)/min(avg_winners, avg_losers)
        
        # Quick significance test
        t_stat, p_val = ttest_ind(winners[feature], losers[feature], equal_var=False, nan_policy="omit")
        
        print(f"Feature: {feature}")
        print(f"  Average (winners): {avg_winners:.2f}")
        print(f"  Average (losers):  {avg_losers:.2f}")
        print(f"  Relative difference:  {relative_diff:.2f}%")
        print(f"  T-test: t={t_stat:.2f}, p={p_val:.4f}")
        print("-"*40)
        
        results.append({
            "Feature": feature,
            "Avg_Winners": avg_winners,
            "Avg_Losers": avg_losers,
            "t-stat": t_stat,
            "p-val": p_val
        })
    
    return pd.DataFrame(results)

def perform_pca_analysis(df, features, target_col='WIN%', n_components=2, n_clusters=2, label_points=False):
    """
    Perform PCA with clustering, WIN% overlay, loadings, biplot, and feature loading plots.

    Parameters:
        df (pd.DataFrame): Input dataframe with team stats
        features (list): List of feature columns to include in PCA
        target_col (str): Column with WIN% (default: 'WIN%')
        n_components (int): Number of principal components (default=2)
        n_clusters (int): Number of clusters for k-means (default=3)
        label_points (bool): Whether to annotate scatterplot with team names

    Returns:
        explained (list): Explained variance ratios for each PC
        loadings_df (pd.DataFrame): PCA loadings (feature contributions)
        results_df (pd.DataFrame): DataFrame with TEAM, PC scores, WIN%, and cluster labels
        cluster_summary (pd.DataFrame): Average WIN% and size per cluster
    """

    # --- Standardize the feature data ---
    X = df[features].values
    X_scaled = StandardScaler().fit_transform(X)

    # --- PCA ---
    pca = PCA(n_components=n_components)
    pcs = pca.fit_transform(X_scaled)

    # Store results
    results_df = pd.DataFrame(pcs, columns=[f"PC{i+1}" for i in range(n_components)])
    results_df[target_col] = df[target_col].values
    if 'TEAM' in df.columns:
        results_df['TEAM'] = df['TEAM'].values

    # --- Clustering ---
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    results_df['Cluster'] = kmeans.fit_predict(results_df[[f"PC{i+1}" for i in range(n_components)]])
    centroids = kmeans.cluster_centers_

    # --- Cluster summary (average WIN% per cluster) ---
    cluster_summary = results_df.groupby('Cluster')[target_col].agg(['mean', 'count']).reset_index()
    cluster_summary.rename(columns={'mean': 'Avg_WIN%', 'count': 'Num_Teams'}, inplace=True)
    best_cluster = cluster_summary.loc[cluster_summary['Avg_WIN%'].idxmax(), 'Cluster']
    cluster_summary['Best'] = cluster_summary['Cluster'] == best_cluster

    # --- Scatterplot with WIN% overlay + centroids + biplot ---
    if n_components >= 2:
        plt.figure(figsize=(10, 6))
        plt.xlim(-5.5, 5.5)
        plt.ylim(-3.5, 3.3)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        scatter = plt.scatter(results_df['PC1'], results_df['PC2'],
                              c=results_df[target_col], cmap='coolwarm', s=80, edgecolor='k')
        plt.colorbar(scatter, label=target_col)

        # Cluster centroids (highlight best one in gold)
        for i, (cx, cy) in enumerate(centroids[:, :2]):
            color = 'orange' if i == best_cluster else 'yellow'
            plt.scatter(cx, cy, c=color, marker='X', s=250, edgecolor='black',
                        label=f'Cluster {i+1}, centroid{" (Best)" if i == best_cluster else ""}')

        # Optional: add team labels
        if label_points and 'TEAM' in results_df.columns:
            for i, team in enumerate(results_df['TEAM']):
                plt.text(results_df['PC1'][i]+0.05, results_df['PC2'][i]+0.05, team, fontsize=8)

        # --- Biplot: add feature loadings as arrows ---
        loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
        for i, feature in enumerate(features):
            plt.arrow(0, 0, loadings[i, 0], loadings[i, 1],
                      color='green', alpha=0.6, head_width=0.05, length_includes_head=True)
            plt.text(loadings[i, 0]*1.15, loadings[i, 1]*1.15, feature,
                     color='green', ha='center', va='center')

        plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}%)", fontsize=13)
        plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}%)", fontsize=13)
        plt.title("PCA with WIN% overlay (2020-2024 period)", fontsize=13)
        plt.xticks(fontsize=13)
        plt.yticks(fontsize=13)
        plt.legend()
        plt.grid(True)
        plt.show()

    # --- Print explained variance ---
    print("\nExplained variance ratio (importance of each PC):")
    for i, ratio in enumerate(pca.explained_variance_ratio_):
        print(f"PC{i+1}: {ratio:.2%}")

    # --- PCA loadings ---
    loadings_df = pd.DataFrame(pca.components_.T,
                               columns=[f"PC{i+1}" for i in range(n_components)],
                               index=features)
    print("\nPCA Loadings (feature contributions):")
    print(loadings_df)

    # --- Feature loading bar plots ---
    for i in range(n_components):
        plt.figure(figsize=(8, 5))
        plt.bar(loadings_df.index, loadings_df.iloc[:, i])
        plt.xticks(rotation=45)
        plt.ylabel("Loading Value")
        plt.title(f"Feature Loadings for PC{i+1}")
        plt.axhline(0, color='black', linewidth=0.8)
        plt.tight_layout()
        plt.show()

    # Optional: plot loadings for PC1 and PC2
    n_components = loadings_df.shape[1]
    y = np.arange(len(loadings_df))  # the label locations
    height = 0.8 / n_components      # the height of each bar
    colors = plt.cm.tab10.colors     # a set of distinct colors

    plt.figure(figsize=(8, 6))

    for i in range(n_components):
        plt.barh(y + i*height, loadings_df.iloc[:, i], height, label=f"PC{i+1}", color=colors[i % len(colors)])
        # Add numeric values next to each bar
        for j, val in enumerate(loadings_df.iloc[:, i]):
            plt.text(val + 0.01*np.sign(val), y[j] + i*height, f"{val:.2f}", va='center', ha='left' if val>=0 else 'right')

    plt.yticks(y + height*(n_components-1)/2, loadings_df.index)
    plt.xlim(-0.6, 0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.xlabel("Loading Value", fontsize=14)
    plt.title("Feature Loadings for Principal Components", fontsize=14)
    plt.axvline(0, color='black', linewidth=0.8)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # --- Print cluster summary ---
    print("\nCluster Summary (Avg WIN% per cluster):")
    print(cluster_summary)

    return pca.explained_variance_ratio_, loadings_df, results_df, cluster_summary

# === Main ===
# Load the CSV file + create database
file_path = 'WNBA_General_2020-2024.csv'
#file_path = 'NBA_General_1997-2024.csv'
WNBA_General_df = pd.read_csv(file_path)
print(WNBA_General_df)

# --- Select features and target ---
X_scaled, y, features, corr_matrix = select_features_and_target(WNBA_General_df)
calculate_corr_matrix(corr_matrix)

# === k-fold cross-validation ===
model = WNBA_MFR_model_cv(X_scaled, y, features)

# --- Perform Shapley value analysis ---
WNBA_shap_analysis(model, X_scaled, features)

# --- Diagnostics ---
model, residuals = regression_diagnostics(
    X_scaled, 
    y, 
    feature_names=features,
    groups=WNBA_General_df['TEAM']  # aligns with rows
)
vif_table = calculate_vif(X_scaled, features)
print(vif_table)

results_df = analyze_features_vs_win(WNBA_General_df, features)

#--- Principal Component Analysis ---
explained, loadings_df, results_df, cluster_summary = perform_pca_analysis(WNBA_General_df, features, target_col='WIN%')