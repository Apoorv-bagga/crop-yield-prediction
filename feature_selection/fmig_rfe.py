"""
Hybrid Feature Selection: FMIG-RFE-SVM Approach.

Implements the complete hybrid feature selection pipeline from the paper:
1. Fisher Score filter → top 10% features (fs1)
2. Mutual Information Gain filter → top 10% features (fs2)
3. Intersection: fs = fs1 ∩ fs2
4. RFE with Random Forest wrapper on intersection set
5. Output: optimized final feature subset X1

Also includes alternative feature selection methods (Boruta, mRMR) for Task 3.

References:
  - Fisher Score: Fisher, R.A. (1936). The use of multiple measurements in taxonomic problems.
  - Mutual Information: Kraskov et al. (2004). Estimating mutual information.
  - RFE: Guyon et al. (2002). Gene selection for cancer classification using SVR.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    mutual_info_regression, 
    RFE, 
    SelectKBest, 
    f_regression
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
import warnings
warnings.filterwarnings("ignore")

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FILTER_TOP_PERCENT, RFE_STEP, RANDOM_SEED


# ============================================================
# FISHER SCORE (Filter Method 1)
# ============================================================

def compute_fisher_score(X, y, n_bins=10):
    """
    Compute Fisher Score for regression by discretizing the target.
    
    WHAT: Fisher Score
    WHY: Measures the discriminative power of each feature. Features with
         high Fisher scores are better at separating different target value
         ranges, making them more useful for prediction.
    HOW: 
      1. Discretize target y into n_bins equal-frequency bins (classes)
      2. For each feature j:
         Fisher(j) = Σ_c n_c * (μ_jc - μ_j)² / Σ_c n_c * σ_jc²
         where μ_jc = mean of feature j in class c
               σ_jc = std of feature j in class c  
               μ_j = overall mean of feature j
               n_c = number of samples in class c
    TRADE-OFFS:
      + Fast computation, no model training needed
      + Captures between-class vs within-class variance
      - Discretization of continuous target introduces information loss
      - Evaluates features independently (ignores interactions)
    
    Args:
        X: Feature matrix (n_samples × n_features)
        y: Target vector (continuous)
        n_bins: Number of bins for target discretization
    
    Returns:
        scores: Array of Fisher scores for each feature
    """
    if isinstance(X, pd.DataFrame):
        X = X.values
    y = np.array(y)
    
    # Discretize target into bins for Fisher Score computation
    _, bin_edges = np.histogram(y, bins=n_bins)
    y_binned = np.digitize(y, bin_edges[:-1]) - 1
    y_binned = np.clip(y_binned, 0, n_bins - 1)
    
    n_samples, n_features = X.shape
    classes = np.unique(y_binned)
    n_classes = len(classes)
    
    scores = np.zeros(n_features)
    
    for j in range(n_features):
        feature_vals = X[:, j]
        overall_mean = np.mean(feature_vals)
        
        between_class = 0.0
        within_class = 0.0
        
        for c in classes:
            mask = (y_binned == c)
            n_c = np.sum(mask)
            if n_c <= 1:
                continue
            
            class_mean = np.mean(feature_vals[mask])
            class_var = np.var(feature_vals[mask])
            
            between_class += n_c * (class_mean - overall_mean) ** 2
            within_class += n_c * class_var
        
        # Fisher Score = between-class variance / within-class variance
        if within_class > 1e-10:
            scores[j] = between_class / within_class
        else:
            scores[j] = 0.0
    
    return scores


def fisher_score_selection(X, y, feature_names=None, top_percent=None):
    """
    Select top features using Fisher Score.
    
    Args:
        X: Feature matrix
        y: Target vector
        feature_names: List of feature names
        top_percent: Fraction of features to select (default: 0.10 = 10%)
    
    Returns:
        selected_features: List of selected feature names
        selected_indices: List of selected feature indices
        scores: Array of all Fisher scores
    """
    if top_percent is None:
        top_percent = FILTER_TOP_PERCENT
    
    if isinstance(X, pd.DataFrame):
        feature_names = X.columns.tolist()
        X = X.values
    elif feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    
    # Compute Fisher scores
    scores = compute_fisher_score(X, y)
    
    # Select top percentage
    n_select = max(1, int(len(feature_names) * top_percent))
    top_indices = np.argsort(scores)[::-1][:n_select]
    
    selected_features = [feature_names[i] for i in sorted(top_indices)]
    selected_indices = sorted(top_indices.tolist())
    
    print(f"[FISHER] Selected top {top_percent*100:.0f}%: {len(selected_features)} features")
    for idx in top_indices:
        print(f"  {feature_names[idx]}: score = {scores[idx]:.4f}")
    
    return selected_features, selected_indices, scores


# ============================================================
# MUTUAL INFORMATION GAIN (Filter Method 2)
# ============================================================

def mutual_info_selection(X, y, feature_names=None, top_percent=None):
    """
    Select top features using Mutual Information Gain.
    
    WHAT: Mutual Information Gain (MIG)
    WHY: Captures non-linear dependencies between features and target that
         Fisher Score (linear) might miss. MI = 0 iff X and Y are independent.
    HOW: 
      MI(X;Y) = ∫∫ p(x,y) log(p(x,y) / (p(x)*p(y))) dx dy
      Estimated using k-nearest neighbor distances (Kraskov estimator).
      Uses sklearn's mutual_info_regression which implements this.
    TRADE-OFFS:
      + Captures non-linear relationships
      + No assumptions about data distribution
      - More computationally expensive than Fisher Score
      - Stochastic estimation (results may vary slightly between runs)
    
    Args:
        X: Feature matrix
        y: Target vector
        feature_names: List of feature names
        top_percent: Fraction of features to select (default: 0.10)
    
    Returns:
        selected_features, selected_indices, mi_scores
    """
    if top_percent is None:
        top_percent = FILTER_TOP_PERCENT
    
    if isinstance(X, pd.DataFrame):
        feature_names = X.columns.tolist()
        X = X.values
    elif feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    
    # Compute Mutual Information scores
    mi_scores = mutual_info_regression(X, y, random_state=RANDOM_SEED)
    
    # Select top percentage
    n_select = max(1, int(len(feature_names) * top_percent))
    top_indices = np.argsort(mi_scores)[::-1][:n_select]
    
    selected_features = [feature_names[i] for i in sorted(top_indices)]
    selected_indices = sorted(top_indices.tolist())
    
    print(f"[MIG] Selected top {top_percent*100:.0f}%: {len(selected_features)} features")
    for idx in top_indices:
        print(f"  {feature_names[idx]}: MI = {mi_scores[idx]:.4f}")
    
    return selected_features, selected_indices, mi_scores


# ============================================================
# HYBRID FMIG-RFE-SVM
# ============================================================

def fmig_rfe_feature_selection(X, y, feature_names=None, top_percent=None, 
                                n_rfe_features=None):
    """
    Complete hybrid FMIG-RFE feature selection pipeline.
    
    Steps (matching paper exactly):
    1. Fisher Score → select top 10% features → fs1
    2. Mutual Information Gain → select top 10% features → fs2
    3. Intersection → fs = fs1 ∩ fs2
    4. RFE with Random Forest on intersection → final features X1
    
    WHAT: FMIG-RFE-SVM Hybrid Feature Selection
    WHY: Combines filter (fast, broad screening) and wrapper (accurate, considers
         feature interactions) approaches. The intersection ensures only features
         validated by BOTH methods pass through, reducing false positives.
    HOW: See steps above. RFE recursively removes least important features using
         the feature importance from a Random Forest model.
    TRADE-OFFS:
      + More robust than any single method (consensus approach)
      + Filter pre-screening reduces computation for expensive wrapper stage
      + Captures both linear (Fisher) and non-linear (MI) relationships
      - Intersection may be empty if filters disagree → handled with union fallback
      - Multiple parameters to tune (top_percent, n_rfe_features)
    """
    if top_percent is None:
        top_percent = FILTER_TOP_PERCENT
    
    if isinstance(X, pd.DataFrame):
        feature_names = X.columns.tolist()
        X_df = X.copy()
        X = X.values
    elif feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        X_df = pd.DataFrame(X, columns=feature_names)
    else:
        X_df = pd.DataFrame(X, columns=feature_names)
    
    y = np.array(y)
    
    print(f"\n{'='*60}")
    print(f"HYBRID FMIG-RFE FEATURE SELECTION")
    print(f"{'='*60}")
    print(f"Starting features: {len(feature_names)}")
    
    # Step 1: Fisher Score filter
    print(f"\n--- Step 1: Fisher Score Filter ---")
    fs1_features, fs1_indices, fisher_scores = fisher_score_selection(
        X, y, feature_names, top_percent
    )
    
    # Step 2: Mutual Information Gain filter
    print(f"\n--- Step 2: Mutual Information Gain Filter ---")
    fs2_features, fs2_indices, mi_scores = mutual_info_selection(
        X, y, feature_names, top_percent
    )
    
    # Step 3: Intersection of Fisher and MI selected features
    print(f"\n--- Step 3: Intersection ---")
    fs_intersection = list(set(fs1_features) & set(fs2_features))
    
    if len(fs_intersection) == 0:
        # Fallback: if intersection is empty, use union instead
        print(f"  [WARNING] Intersection is empty! Using union instead.")
        fs_intersection = list(set(fs1_features) | set(fs2_features))
    
    fs_intersection.sort()
    print(f"  Fisher selected: {len(fs1_features)} features")
    print(f"  MI selected: {len(fs2_features)} features")
    print(f"  Intersection: {len(fs_intersection)} features")
    print(f"  Features: {fs_intersection}")
    
    # Get intersection feature indices
    fs_indices = [feature_names.index(f) for f in fs_intersection]
    X_filtered = X[:, fs_indices]
    
    # Step 4: RFE with Random Forest wrapper
    print(f"\n--- Step 4: RFE with Random Forest Wrapper ---")
    
    if n_rfe_features is None:
        # Select approximately half of the intersection features or at least 3
        n_rfe_features = max(3, len(fs_intersection) // 2)
    
    n_rfe_features = min(n_rfe_features, len(fs_intersection))
    
    # Use Random Forest as the estimator for RFE (as per paper)
    rf_estimator = RandomForestRegressor(
        n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1
    )
    
    rfe = RFE(
        estimator=rf_estimator,
        n_features_to_select=n_rfe_features,
        step=RFE_STEP,
    )
    rfe.fit(X_filtered, y)
    
    # Get final selected features
    rfe_mask = rfe.support_
    final_features = [fs_intersection[i] for i in range(len(fs_intersection)) if rfe_mask[i]]
    final_indices = [feature_names.index(f) for f in final_features]
    
    print(f"  RFE selected: {len(final_features)} features from {len(fs_intersection)}")
    print(f"  Final features: {final_features}")
    
    # Feature ranking from RFE
    rfe_ranking = rfe.ranking_
    print(f"\n  RFE Feature Rankings:")
    for i, feat in enumerate(fs_intersection):
        status = "✓ SELECTED" if rfe_mask[i] else f"  rank={rfe_ranking[i]}"
        print(f"    {feat}: {status}")
    
    print(f"\n{'='*60}")
    print(f"FMIG-RFE RESULT: {len(feature_names)} -> {len(final_features)} features")
    print(f"{'='*60}")
    
    return final_features, final_indices, {
        "fisher_features": fs1_features,
        "fisher_scores": fisher_scores,
        "mi_features": fs2_features,
        "mi_scores": mi_scores,
        "intersection_features": fs_intersection,
        "rfe_features": final_features,
        "rfe_ranking": rfe_ranking,
    }


# ============================================================
# ALTERNATIVE FEATURE SELECTION METHODS (Task 3)
# ============================================================

def boruta_selection(X, y, feature_names=None):
    """
    Boruta feature selection — all-relevant feature selection method.
    
    WHAT: Boruta Algorithm
    WHY: Unlike most FS methods that find a minimal optimal subset, Boruta finds
         ALL features that carry useful information. Good for understanding which
         features matter, not just finding a compact set.
    HOW: Creates shadow features (shuffled copies), trains RF on original + shadow,
         compares feature importance to shadow importance, iteratively confirms/rejects.
    TRADE-OFFS:
      + Finds ALL relevant features, not just the best few
      + Statistically rigorous (hypothesis testing against shadow features)
      - Computationally expensive (many RF trainings)
      - May select more features than needed (less parsimonious)
    """
    if isinstance(X, pd.DataFrame):
        feature_names = X.columns.tolist()
        X = X.values
    elif feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    
    try:
        from boruta import BorutaPy
        
        rf = RandomForestRegressor(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1)
        boruta = BorutaPy(rf, n_estimators='auto', random_state=RANDOM_SEED, max_iter=100)
        boruta.fit(X, y)
        
        selected_mask = boruta.support_
        selected_features = [feature_names[i] for i in range(len(feature_names)) if selected_mask[i]]
        selected_indices = [i for i in range(len(feature_names)) if selected_mask[i]]
        
        print(f"[BORUTA] Selected {len(selected_features)} features")
        
    except ImportError:
        print("[BORUTA] boruta package not installed. Using RF importance fallback.")
        # Fallback: use Random Forest feature importance
        rf = RandomForestRegressor(n_estimators=100, random_state=RANDOM_SEED)
        rf.fit(X, y)
        importances = rf.feature_importances_
        threshold = np.mean(importances)
        selected_mask = importances > threshold
        selected_features = [feature_names[i] for i in range(len(feature_names)) if selected_mask[i]]
        selected_indices = [i for i in range(len(feature_names)) if selected_mask[i]]
        print(f"[RF-IMP] Selected {len(selected_features)} features (importance > mean)")
    
    return selected_features, selected_indices


def mrmr_selection(X, y, feature_names=None, n_features=10):
    """
    Minimum Redundancy Maximum Relevance (mRMR) feature selection.
    
    WHAT: mRMR (minimum Redundancy Maximum Relevance)
    WHY: Balances relevance (how predictive a feature is) with redundancy
         (how much it overlaps with already-selected features).
    HOW: Greedy forward selection maximizing: max_relevance - max_redundancy
         relevance = MI(feature, target)
         redundancy = (1/|S|) * Σ MI(feature, selected_feature) for all selected
    TRADE-OFFS:
      + Explicitly handles redundancy (unlike Fisher/MI alone)
      + Produces a ranked list, can select any number of features
      - Greedy approach may not find globally optimal subset
      - MI estimation can be noisy for small datasets
    """
    if isinstance(X, pd.DataFrame):
        feature_names = X.columns.tolist()
        X = X.values
    elif feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    
    n_total = X.shape[1]
    n_features = min(n_features, n_total)
    
    # Compute MI of each feature with target
    mi_target = mutual_info_regression(X, y, random_state=RANDOM_SEED)
    
    selected = []
    remaining = list(range(n_total))
    
    # First feature: highest MI with target
    best_first = np.argmax(mi_target)
    selected.append(best_first)
    remaining.remove(best_first)
    
    # Greedy forward selection
    for _ in range(n_features - 1):
        best_score = -np.inf
        best_feature = None
        
        for candidate in remaining:
            # Relevance: MI with target
            relevance = mi_target[candidate]
            
            # Redundancy: average MI with already selected features
            redundancy = 0
            for sel in selected:
                mi_pair = mutual_info_regression(
                    X[:, candidate].reshape(-1, 1),
                    X[:, sel],
                    random_state=RANDOM_SEED
                )[0]
                redundancy += mi_pair
            redundancy /= len(selected)
            
            # mRMR score
            mrmr_score = relevance - redundancy
            
            if mrmr_score > best_score:
                best_score = mrmr_score
                best_feature = candidate
        
        if best_feature is not None:
            selected.append(best_feature)
            remaining.remove(best_feature)
    
    selected_features = [feature_names[i] for i in selected]
    print(f"[mRMR] Selected {len(selected_features)} features")
    for i, idx in enumerate(selected):
        print(f"  {i+1}. {feature_names[idx]} (MI={mi_target[idx]:.4f})")
    
    return selected_features, selected
