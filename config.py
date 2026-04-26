"""
Configuration constants and hyperparameters for the crop yield prediction system.
Based on: Abdel-salam et al. (2024), Neural Computing and Applications.
"""

import os
import numpy as np

# ============================================================
# GENERAL SETTINGS
# ============================================================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Set True for quick testing (fewer iterations, smaller population)
FAST_MODE = False

# Project paths
try:
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
except NameError:
    PROJECT_ROOT = os.getcwd()
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

# Create directories
for d in [DATA_DIR, RESULTS_DIR, FIGURES_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# DATASET SETTINGS
# ============================================================
DATASET_PATH = os.path.join(DATA_DIR, "paddy_crop_dataset.csv")
TARGET_COLUMN = "Yield_kg_per_hectare"
N_SAMPLES = 500  # ~25 years × 6 taluks × ~3 seasons
N_FEATURES = 45

# Taluks in Vellore district (as per paper)
TALUKS = ["Ponnai", "Sholinghur", "Arcot", "Thimiri", "Ammur", "Kalavai"]
YEARS = list(range(1998, 2023))  # 25 years of data

# ============================================================
# CROSS-VALIDATION SETTINGS
# ============================================================
N_CV_FOLDS = 5
TEST_SIZE_RATIO = 0.25  # 75% train, 25% test

# ============================================================
# PREPROCESSING SETTINGS
# ============================================================
# K-Means clustering — test k = 8, 10, 12
KMEANS_K_VALUES = [8, 10, 12]
KMEANS_DEFAULT_K = 10  # Best from paper

# CFS — top features per cluster
CFS_TOP_N_PER_CLUSTER = 3  # Select top N features from each cluster

# ============================================================
# FEATURE SELECTION SETTINGS
# ============================================================
# Fisher Score & MIG — top percentage
FILTER_TOP_PERCENT = 0.10  # Top 10% of features

# RFE settings
RFE_N_FEATURES_TO_SELECT = "auto"  # Let RFE decide optimal
RFE_STEP = 1  # Remove 1 feature per iteration

# ============================================================
# ICOA OPTIMIZATION SETTINGS
# ============================================================
if FAST_MODE:
    ICOA_POP_SIZE = 15
    ICOA_MAX_ITER = 30
else:
    ICOA_POP_SIZE = 30
    ICOA_MAX_ITER = 100

# SVR hyperparameter search bounds
SVR_C_BOUNDS = [0.01, 1000.0]      # Penalty factor C
SVR_GAMMA_BOUNDS = [0.001, 10.0]   # RBF kernel bandwidth σ (gamma)

# ============================================================
# MODEL HYPERPARAMETERS (baseline configurations from paper Table 1)
# ============================================================
MODEL_CONFIGS = {
    "SVR": {
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
        "epsilon": 0.1,
    },
    "RandomForest": {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "random_state": RANDOM_SEED,
    },
    "DecisionTree": {
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "random_state": RANDOM_SEED,
    },
    "KNN": {
        "n_neighbors": 5,
        "weights": "uniform",
        "algorithm": "auto",
    },
    "GradientBoosting": {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.1,
        "random_state": RANDOM_SEED,
    },
    "XGBoost": {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": RANDOM_SEED,
        "verbosity": 0,
    },
    "LightGBM": {
        "n_estimators": 200,
        "max_depth": -1,
        "learning_rate": 0.1,
        "random_state": RANDOM_SEED,
        "verbose": -1,
    },
    "CatBoost": {
        "iterations": 200,
        "depth": 6,
        "learning_rate": 0.1,
        "random_seed": RANDOM_SEED,
        "verbose": 0,
    },
}

# ============================================================
# OPTUNA SETTINGS
# ============================================================
if FAST_MODE:
    OPTUNA_N_TRIALS = 30
else:
    OPTUNA_N_TRIALS = 100

# ============================================================
# ALTERNATIVE OPTIMIZER SETTINGS
# ============================================================
if FAST_MODE:
    ALT_OPT_POP_SIZE = 15
    ALT_OPT_MAX_ITER = 30
else:
    ALT_OPT_POP_SIZE = 30
    ALT_OPT_MAX_ITER = 100

# ============================================================
# EVALUATION METRICS LIST
# ============================================================
METRICS_LIST = ["MAE", "MSE", "RMSE", "R2", "MAPE", "MedAE", "Training_Time"]
