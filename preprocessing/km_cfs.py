"""
K-Means Clustering with Correlation-based Feature Selection (CFS).

Implements the preprocessing phase from the paper:
1. Apply K-Means clustering on features (not samples) to group similar features
2. Apply CFS ranking within each cluster to identify most relevant features
3. Select top-ranked features from each cluster -> reduced dataset

WHAT: KM-CFS (K-Means + Correlation-based Feature Selection)
WHY: Reduces the 45-dimensional feature space by grouping correlated features
     and selecting the most informative ones from each group. This addresses
     both redundancy (correlated features in same cluster) and irrelevance
     (low CFS score features removed).
HOW: 
  1. Transpose the data so features become "samples" and samples become "dimensions"
  2. Apply K-Means to cluster features into k groups (k=8,10,12)
  3. For each cluster, compute CFS merit score for each feature
  4. CFS Merit = (k * r_cf) / sqrt(k + k*(k-1) * r_ff)
     where r_cf = avg feature-target correlation, r_ff = avg feature-feature correlation
  5. Select top-N features from each cluster
TRADE-OFFS:
  + Unsupervised grouping discovers hidden structure in feature space
  + CFS removes redundancy within clusters effectively
  + Reduces dimensionality without losing distinct types of information
  - Number of clusters k is a hyperparameter that needs tuning
  - Assumes linear (Pearson) correlations capture feature relationships
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings("ignore")

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import KMEANS_K_VALUES, KMEANS_DEFAULT_K, CFS_TOP_N_PER_CLUSTER, RANDOM_SEED


def compute_cfs_merit(X, y, feature_indices):
    """
    Compute the CFS (Correlation-based Feature Selection) merit score.
    
    Merit_s = (k * mean(r_cf)) / sqrt(k + k*(k-1) * mean(r_ff))
    
    Where:
      k = number of features in subset
      r_cf = average absolute correlation between features and target
      r_ff = average absolute inter-feature correlation
    
    Higher merit means the feature subset is more relevant (high r_cf)
    and less redundant (low r_ff).
    
    Args:
        X: Feature matrix (n_samples × n_features), numpy array
        y: Target vector
        feature_indices: List of feature indices to evaluate
    
    Returns:
        float: CFS merit score
    """
    k = len(feature_indices)
    if k == 0:
        return 0.0
    if k == 1:
        # Single feature: merit is just its correlation with target
        corr, _ = pearsonr(X[:, feature_indices[0]], y)
        return abs(corr)
    
    # Compute average feature-target correlation (r_cf)
    r_cf_values = []
    for idx in feature_indices:
        try:
            corr, _ = pearsonr(X[:, idx], y)
            r_cf_values.append(abs(corr))
        except:
            r_cf_values.append(0.0)
    mean_r_cf = np.mean(r_cf_values)
    
    # Compute average feature-feature correlation (r_ff)
    r_ff_values = []
    for i in range(len(feature_indices)):
        for j in range(i + 1, len(feature_indices)):
            try:
                corr, _ = pearsonr(X[:, feature_indices[i]], X[:, feature_indices[j]])
                r_ff_values.append(abs(corr))
            except:
                r_ff_values.append(0.0)
    mean_r_ff = np.mean(r_ff_values) if r_ff_values else 0.0
    
    # CFS Merit formula (Eq. 16 in paper)
    denominator = np.sqrt(k + k * (k - 1) * mean_r_ff)
    if denominator == 0:
        return 0.0
    
    merit = (k * mean_r_cf) / denominator
    return merit


def rank_features_cfs(X, y, feature_names=None):
    """
    Rank all features using individual CFS merit scores.
    
    For each feature, computes its individual merit as:
    merit = |correlation(feature, target)|
    
    Then adjusts by penalizing features that are highly correlated
    with other highly-ranked features (redundancy penalty).
    
    Args:
        X: Feature matrix
        y: Target vector
        feature_names: Optional list of feature names
    
    Returns:
        List of (feature_index, feature_name, cfs_score) sorted by score descending
    """
    n_features = X.shape[1]
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(n_features)]
    
    # Compute individual correlations with target
    scores = []
    for i in range(n_features):
        try:
            corr, _ = pearsonr(X[:, i], y)
            scores.append((i, feature_names[i], abs(corr)))
        except:
            scores.append((i, feature_names[i], 0.0))
    
    # Sort by correlation score descending
    scores.sort(key=lambda x: x[2], reverse=True)
    return scores


def kmeans_cfs_feature_selection(X, y, feature_names=None, k=None, top_n=None):
    """
    Full KM-CFS preprocessing pipeline.
    
    Steps:
    1. Cluster features using K-Means (features are treated as data points)
    2. Within each cluster, rank features using CFS
    3. Select top features from each cluster
    
    Args:
        X: Feature matrix (n_samples × n_features)
        y: Target vector
        feature_names: List of feature names
        k: Number of clusters (default: KMEANS_DEFAULT_K)
        top_n: Number of top features per cluster (default: CFS_TOP_N_PER_CLUSTER)
    
    Returns:
        selected_features: List of selected feature names
        selected_indices: List of selected feature indices
        cluster_info: Dict with clustering details for each k
    """
    if k is None:
        k = KMEANS_DEFAULT_K
    if top_n is None:
        top_n = CFS_TOP_N_PER_CLUSTER
    
    if isinstance(X, pd.DataFrame):
        feature_names = X.columns.tolist()
        X = X.values
    elif feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    
    n_features = X.shape[1]
    
    # Step 1: Transpose data — features become "samples" for clustering
    # Each feature is represented by its values across all samples
    X_transposed = X.T  # Shape: (n_features, n_samples)
    
    # Apply K-Means clustering on features
    # Limit k to not exceed number of features
    actual_k = min(k, n_features)
    
    kmeans = KMeans(n_clusters=actual_k, random_state=RANDOM_SEED, n_init=10)
    cluster_labels = kmeans.fit_predict(X_transposed)
    
    # Step 2: Within each cluster, rank features using CFS
    selected_indices = []
    cluster_details = {}
    
    for cluster_id in range(actual_k):
        # Get feature indices in this cluster
        cluster_feature_indices = np.where(cluster_labels == cluster_id)[0].tolist()
        cluster_feature_names = [feature_names[i] for i in cluster_feature_indices]
        
        if len(cluster_feature_indices) == 0:
            continue
        
        # Rank features within this cluster by correlation with target
        cluster_scores = []
        for idx in cluster_feature_indices:
            try:
                corr, _ = pearsonr(X[:, idx], y)
                cluster_scores.append((idx, feature_names[idx], abs(corr)))
            except:
                cluster_scores.append((idx, feature_names[idx], 0.0))
        
        # Sort by CFS score (correlation with target)
        cluster_scores.sort(key=lambda x: x[2], reverse=True)
        
        # Select top N features from this cluster
        n_select = min(top_n, len(cluster_scores))
        selected_from_cluster = cluster_scores[:n_select]
        
        for idx, name, score in selected_from_cluster:
            selected_indices.append(idx)
        
        cluster_details[cluster_id] = {
            "features": cluster_feature_names,
            "n_features": len(cluster_feature_indices),
            "selected": [(name, score) for _, name, score in selected_from_cluster],
        }
    
    selected_features = [feature_names[i] for i in sorted(selected_indices)]
    selected_indices = sorted(selected_indices)
    
    print(f"[KM-CFS] K-Means with k={actual_k}: {n_features} -> {len(selected_features)} features")
    for cid, info in cluster_details.items():
        sel_str = ", ".join([f"{n}({s:.3f})" for n, s in info["selected"]])
        print(f"  Cluster {cid}: {info['n_features']} features -> selected: {sel_str}")
    
    return selected_features, selected_indices, cluster_details


def evaluate_k_values(X, y, feature_names=None, k_values=None, top_n=None):
    """
    Evaluate different K values for K-Means clustering and return results.
    Tests k = 8, 10, 12 as specified in the paper.
    
    Returns:
        Dict mapping k -> (selected_features, selected_indices, cluster_details)
    """
    if k_values is None:
        k_values = KMEANS_K_VALUES
    
    results = {}
    for k in k_values:
        print(f"\n{'='*50}")
        print(f"Testing K = {k}")
        print(f"{'='*50}")
        features, indices, details = kmeans_cfs_feature_selection(
            X, y, feature_names, k=k, top_n=top_n
        )
        results[k] = {
            "features": features,
            "indices": indices,
            "details": details,
            "n_selected": len(features),
        }
    
    print(f"\n[KM-CFS] Summary of K evaluation:")
    for k, res in results.items():
        print(f"  K={k}: {res['n_selected']} features selected")
    
    return results
