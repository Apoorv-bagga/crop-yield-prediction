"""
Main Runner — Crop Yield Prediction System.
Orchestrates all 4 tasks: Baseline, Paper Replication, Improvements, Comparison.
Based on: Abdel-salam et al. (2024), Neural Computing and Applications.
"""
import numpy as np
import pandas as pd
import time
import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *

from data.generate_dataset import load_dataset, get_feature_columns
from preprocessing.normalizer import normalize_dataset, DataNormalizer
from preprocessing.km_cfs import kmeans_cfs_feature_selection, evaluate_k_values
from feature_selection.fmig_rfe import fmig_rfe_feature_selection, boruta_selection, mrmr_selection
from evaluation.metrics import (compute_all_metrics, forward_chaining_cv, 
                                 train_evaluate_model, results_to_dataframe)
from evaluation.visualization import (plot_actual_vs_predicted, plot_convergence_curves,
                                       plot_feature_importance, plot_residual_diagnostics,
                                       plot_model_comparison)

from sklearn.svm import SVR
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                               StackingRegressor, VotingRegressor)
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.decomposition import PCA

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False


def get_all_models():
    """Return dict of model_name → (model_class, params)."""
    models = {
        "SVR": (SVR, MODEL_CONFIGS["SVR"]),
        "Random Forest": (RandomForestRegressor, MODEL_CONFIGS["RandomForest"]),
        "Decision Tree": (DecisionTreeRegressor, MODEL_CONFIGS["DecisionTree"]),
        "KNN (k=5)": (KNeighborsRegressor, MODEL_CONFIGS["KNN"]),
        "Gradient Boosting": (GradientBoostingRegressor, MODEL_CONFIGS["GradientBoosting"]),
    }
    if HAS_XGB:
        models["XGBoost"] = (XGBRegressor, MODEL_CONFIGS["XGBoost"])
    if HAS_LGBM:
        models["LightGBM"] = (LGBMRegressor, MODEL_CONFIGS["LightGBM"])
    if HAS_CATBOOST:
        models["CatBoost"] = (CatBoostRegressor, MODEL_CONFIGS["CatBoost"])
    return models


def run_task1_baseline(X, y, feature_names):
    """TASK 1: Train all models on FULL dataset (no feature selection)."""
    print("\n" + "="*70)
    print("TASK 1: BASELINE — All Models on Full Dataset (No Feature Selection)")
    print("="*70)
    
    models = get_all_models()
    results = {}
    predictions = {}
    
    scaler = DataNormalizer("zscore")
    X_scaled = scaler.fit_transform(pd.DataFrame(X, columns=feature_names))
    
    for name, (cls, params) in models.items():
        print(f"\n--- {name} ---")
        avg_metrics, fold_metrics, preds = forward_chaining_cv(
            cls, params, X_scaled.values, y, n_splits=N_CV_FOLDS, verbose=True
        )
        results[name] = avg_metrics
        predictions[name] = preds
    
    df = results_to_dataframe(results)
    print(f"\n{'='*70}")
    print("TASK 1 RESULTS — Baseline (No Feature Selection)")
    print("="*70)
    print(df.to_string())
    return results, predictions, df


def run_task2_paper_method(X, y, feature_names):
    """TASK 2: Replicate the paper's framework (KM-CFS + FMIG-RFE + ICOA-SVR)."""
    print("\n" + "="*70)
    print("TASK 2: PAPER'S METHOD — KM-CFS + FMIG-RFE + Optimized SVR")
    print("="*70)
    
    # Step 1: Preprocessing — KM-CFS
    print("\n--- Step 1: K-Means Clustering + CFS ---")
    km_results = evaluate_k_values(X, y, feature_names, k_values=KMEANS_K_VALUES)
    
    # Use k=10 as default (paper's choice)
    best_k = KMEANS_DEFAULT_K
    reduced_features = km_results[best_k]["features"]
    reduced_indices = km_results[best_k]["indices"]
    X_reduced = X[:, reduced_indices]
    print(f"\nUsing k={best_k}: {len(reduced_features)} features selected")
    
    # Step 2: Hybrid Feature Selection — FMIG-RFE
    print("\n--- Step 2: FMIG-RFE Hybrid Feature Selection ---")
    final_features, final_indices, fs_info = fmig_rfe_feature_selection(
        X_reduced, y, reduced_features
    )
    
    # Map final indices back to original feature space
    original_indices = [reduced_indices[i] for i in final_indices]
    X_selected = X[:, original_indices]
    print(f"\nFinal selected features ({len(final_features)}): {final_features}")
    
    # Step 3: Train all models with selected features
    print("\n--- Step 3: Training Models with Selected Features ---")
    scaler = DataNormalizer("zscore")
    X_scaled = scaler.fit_transform(pd.DataFrame(X_selected, columns=final_features))
    
    models = get_all_models()
    results = {}
    predictions = {}
    
    for name, (cls, params) in models.items():
        print(f"\n--- {name} ---")
        avg_metrics, fold_metrics, preds = forward_chaining_cv(
            cls, params, X_scaled.values, y, n_splits=N_CV_FOLDS, verbose=True
        )
        results[name] = avg_metrics
        predictions[name] = preds
    
    # Step 4: Optimize SVR with ICOA (and alternatives)
    print("\n--- Step 4: SVR Hyperparameter Optimization ---")
    tscv = TimeSeriesSplit(n_splits=N_CV_FOLDS)
    splits = list(tscv.split(X_scaled))
    train_idx, test_idx = splits[-1]  # Use last fold for optimization
    X_tr, X_te = X_scaled.values[train_idx], X_scaled.values[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]
    
    from optimization.icoa import optimize_svr_all_methods
    opt_results, best_method = optimize_svr_all_methods(X_tr, y_tr, cv=3)
    
    # Train SVR with best optimized parameters
    best_params = opt_results[best_method]["params"]
    optimized_svr = SVR(kernel='rbf', C=best_params['C'], gamma=best_params['gamma'], epsilon=0.1)
    
    start_t = time.time()
    optimized_svr.fit(X_tr, y_tr)
    train_t = time.time() - start_t
    y_pred_opt = optimized_svr.predict(X_te)
    
    opt_metrics = compute_all_metrics(y_te, y_pred_opt, train_t)
    results[f"Optimized SVR ({best_method})"] = opt_metrics
    predictions[f"Optimized SVR ({best_method})"] = {"y_true": y_te, "y_pred": y_pred_opt}
    
    print(f"\nOptimized SVR ({best_method}): R²={opt_metrics['R2']:.4f}, "
          f"RMSE={opt_metrics['RMSE']:.4f}")
    
    df = results_to_dataframe(results)
    print(f"\n{'='*70}")
    print("TASK 2 RESULTS — Paper's Method")
    print("="*70)
    print(df.to_string())
    
    return results, predictions, df, fs_info, opt_results


def run_task3_improvements(X, y, feature_names, task2_features=None, task2_indices=None):
    """TASK 3: Improve beyond the paper (target: beat R²=0.572)."""
    print("\n" + "="*70)
    print("TASK 3: IMPROVEMENTS — Beat the Paper's Best R²=0.572")
    print("="*70)
    
    results = {}
    predictions = {}
    
    # Use full features with standard scaling for improvement experiments
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    tscv = TimeSeriesSplit(n_splits=N_CV_FOLDS)
    splits = list(tscv.split(X_scaled))
    train_idx, test_idx = splits[-1]
    X_tr, X_te = X_scaled[train_idx], X_scaled[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]
    
    # A) ADVANCED MODELS
    print("\n--- A) Advanced Models ---")
    advanced_models = {}
    if HAS_XGB:
        advanced_models["XGBoost (tuned)"] = (XGBRegressor, {
            "n_estimators": 500, "max_depth": 8, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1,
            "reg_lambda": 1.0, "random_state": RANDOM_SEED, "verbosity": 0,
        })
    if HAS_LGBM:
        advanced_models["LightGBM (tuned)"] = (LGBMRegressor, {
            "n_estimators": 500, "max_depth": 10, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1,
            "reg_lambda": 1.0, "random_state": RANDOM_SEED, "verbose": -1,
        })
    if HAS_CATBOOST:
        advanced_models["CatBoost (tuned)"] = (CatBoostRegressor, {
            "iterations": 500, "depth": 8, "learning_rate": 0.05,
            "random_seed": RANDOM_SEED, "verbose": 0,
        })
    
    # MLP with dropout-like regularization
    advanced_models["MLP Neural Net"] = (MLPRegressor, {
        "hidden_layer_sizes": (128, 64, 32), "activation": "relu",
        "solver": "adam", "alpha": 0.01, "max_iter": 500,
        "early_stopping": True, "validation_fraction": 0.15,
        "random_state": RANDOM_SEED,
    })
    
    for name, (cls, params) in advanced_models.items():
        print(f"\n--- {name} ---")
        metrics, model, y_pred = train_evaluate_model(
            cls, params, X_tr, X_te, y_tr, y_te, name
        )
        results[name] = metrics
        predictions[name] = {"y_true": y_te, "y_pred": y_pred}
    
    # B) ENSEMBLE MODELS
    print("\n--- B) Ensemble Models ---")
    estimators_stack = [
        ('svr', SVR(kernel='rbf', C=10, gamma='scale')),
        ('rf', RandomForestRegressor(n_estimators=200, random_state=RANDOM_SEED)),
    ]
    if HAS_XGB:
        estimators_stack.append(
            ('xgb', XGBRegressor(n_estimators=200, random_state=RANDOM_SEED, verbosity=0))
        )
    
    # Stacking Ensemble
    try:
        stacking = StackingRegressor(
            estimators=estimators_stack, final_estimator=Ridge(alpha=1.0), cv=3
        )
        start_t = time.time()
        stacking.fit(X_tr, y_tr)
        train_t = time.time() - start_t
        y_pred_stack = stacking.predict(X_te)
        metrics = compute_all_metrics(y_te, y_pred_stack, train_t)
        results["Stacking Ensemble"] = metrics
        predictions["Stacking Ensemble"] = {"y_true": y_te, "y_pred": y_pred_stack}
        print(f"Stacking Ensemble: R²={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f}")
    except Exception as e:
        print(f"Stacking failed: {e}")
    
    # Voting Ensemble
    try:
        voting_estimators = [
            ('svr', SVR(kernel='rbf', C=10, gamma='scale')),
            ('rf', RandomForestRegressor(n_estimators=200, random_state=RANDOM_SEED)),
            ('gb', GradientBoostingRegressor(n_estimators=200, random_state=RANDOM_SEED)),
        ]
        voting = VotingRegressor(estimators=voting_estimators)
        start_t = time.time()
        voting.fit(X_tr, y_tr)
        train_t = time.time() - start_t
        y_pred_vote = voting.predict(X_te)
        metrics = compute_all_metrics(y_te, y_pred_vote, train_t)
        results["Voting Ensemble"] = metrics
        predictions["Voting Ensemble"] = {"y_true": y_te, "y_pred": y_pred_vote}
        print(f"Voting Ensemble: R²={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f}")
    except Exception as e:
        print(f"Voting failed: {e}")
    
    # C) FEATURE ENGINEERING
    print("\n--- C) Feature Engineering: Polynomial + PCA ---")
    try:
        # Polynomial features on top 10 features (by RF importance)
        rf_temp = RandomForestRegressor(n_estimators=100, random_state=RANDOM_SEED)
        rf_temp.fit(X_tr, y_tr)
        top10_idx = np.argsort(rf_temp.feature_importances_)[::-1][:10]
        
        poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
        X_tr_poly = poly.fit_transform(X_tr[:, top10_idx])
        X_te_poly = poly.transform(X_te[:, top10_idx])
        
        # PCA to reduce poly features
        n_components = min(20, X_tr_poly.shape[1], X_tr_poly.shape[0])
        pca = PCA(n_components=n_components)
        X_tr_pca = pca.fit_transform(X_tr_poly)
        X_te_pca = pca.transform(X_te_poly)
        
        if HAS_XGB:
            xgb_poly = XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                                     random_state=RANDOM_SEED, verbosity=0)
            start_t = time.time()
            xgb_poly.fit(X_tr_pca, y_tr)
            train_t = time.time() - start_t
            y_pred_poly = xgb_poly.predict(X_te_pca)
            metrics = compute_all_metrics(y_te, y_pred_poly, train_t)
            results["XGBoost + Poly + PCA"] = metrics
            predictions["XGBoost + Poly + PCA"] = {"y_true": y_te, "y_pred": y_pred_poly}
            print(f"XGBoost + Poly + PCA: R²={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f}")
    except Exception as e:
        print(f"Poly+PCA failed: {e}")
    
    # D) OPTUNA-TUNED XGBOOST (often best)
    print("\n--- D) Optuna-Tuned XGBoost ---")
    if HAS_XGB:
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            
            def xgb_objective(trial):
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                    "max_depth": trial.suggest_int("max_depth", 3, 12),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
                    "random_state": RANDOM_SEED, "verbosity": 0,
                }
                model = XGBRegressor(**params)
                from sklearn.model_selection import cross_val_score
                scores = cross_val_score(model, X_tr, y_tr, scoring='neg_mean_squared_error', cv=3)
                return -np.mean(scores)
            
            study = optuna.create_study(direction="minimize",
                                        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
            study.optimize(xgb_objective, n_trials=OPTUNA_N_TRIALS, show_progress_bar=False)
            
            best_xgb = XGBRegressor(**study.best_params, random_state=RANDOM_SEED, verbosity=0)
            start_t = time.time()
            best_xgb.fit(X_tr, y_tr)
            train_t = time.time() - start_t
            y_pred_optxgb = best_xgb.predict(X_te)
            metrics = compute_all_metrics(y_te, y_pred_optxgb, train_t)
            results["Optuna-XGBoost"] = metrics
            predictions["Optuna-XGBoost"] = {"y_true": y_te, "y_pred": y_pred_optxgb}
            print(f"Optuna-XGBoost: R²={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f}")
            print(f"  Best params: {study.best_params}")
        except Exception as e:
            print(f"Optuna-XGBoost failed: {e}")
    
    df = results_to_dataframe(results)
    print(f"\n{'='*70}")
    print("TASK 3 RESULTS — Improvements")
    print("="*70)
    print(df.to_string())
    
    return results, predictions, df


def run_task4_comparison(task1_results, task2_results, task3_results):
    """TASK 4: Create comprehensive comparison table."""
    print("\n" + "="*70)
    print("TASK 4: COMPREHENSIVE COMPARISON TABLE")
    print("="*70)
    
    all_results = {}
    
    # Add Task 1 results with prefix
    for name, metrics in task1_results.items():
        all_results[f"[Baseline] {name}"] = metrics
    
    # Add Task 2 results
    for name, metrics in task2_results.items():
        all_results[f"[Paper] {name}"] = metrics
    
    # Add Task 3 results
    for name, metrics in task3_results.items():
        all_results[f"[Improved] {name}"] = metrics
    
    df = results_to_dataframe(all_results)
    
    # Sort by R² descending
    df = df.sort_values("R2", ascending=False)
    
    print("\nMASTER COMPARISON TABLE (sorted by R²)")
    print("="*100)
    print(df.to_string())
    
    # Find best model
    best_model = df.index[0]
    best_r2 = df.iloc[0]["R2"]
    
    print(f"\n{'='*70}")
    print(f"BEST MODEL: {best_model}")
    print(f"BEST R²: {best_r2:.4f}")
    print(f"PAPER'S BEST R²: 0.572")
    
    if best_r2 > 0.572:
        improvement = ((best_r2 - 0.572) / 0.572) * 100
        print(f"✓ IMPROVEMENT: +{improvement:.1f}% over paper's best!")
    else:
        print(f"✗ Did not beat paper's best R²=0.572")
    print(f"{'='*70}")
    
    # Save to markdown
    save_comparison_table(df)
    
    return df


def save_comparison_table(df):
    """Save results to markdown file."""
    path = os.path.join(RESULTS_DIR, "comparison_tables.md")
    with open(path, "w") as f:
        f.write("# Crop Yield Prediction — Comprehensive Results\n\n")
        f.write("## Master Comparison Table\n\n")
        f.write("Sorted by R² (descending). Paper's best: R² = 0.572\n\n")
        f.write(df.to_markdown())
        f.write("\n\n## Key Findings\n\n")
        
        best = df.iloc[0]
        f.write(f"- **Best Model**: {df.index[0]}\n")
        f.write(f"- **Best R²**: {best['R2']:.4f}\n")
        f.write(f"- **Best RMSE**: {best['RMSE']:.4f}\n")
        f.write(f"- **Best MAE**: {best['MAE']:.4f}\n")
        
        if best['R2'] > 0.572:
            improvement = ((best['R2'] - 0.572) / 0.572) * 100
            f.write(f"- **Improvement over paper**: +{improvement:.1f}%\n")
    
    print(f"[SAVE] Results saved to {path}")


def generate_plots(all_predictions, all_results):
    """Generate all visualization plots."""
    print("\n--- Generating Plots ---")
    
    # Actual vs Predicted for best models
    for name, preds in all_predictions.items():
        if len(name) < 40:  # Skip very long names
            try:
                plot_actual_vs_predicted(preds["y_true"], preds["y_pred"], name)
            except Exception:
                pass
    
    # Model comparison bar charts
    try:
        df = results_to_dataframe(all_results)
        for metric in ["R2", "RMSE", "MAE"]:
            plot_model_comparison(df, metric)
    except Exception:
        pass
    
    # Residual diagnostics for best model
    best_name = max(all_results.keys(), key=lambda k: all_results[k].get("R2", -999))
    if best_name in all_predictions:
        try:
            preds = all_predictions[best_name]
            plot_residual_diagnostics(preds["y_true"], preds["y_pred"], best_name)
        except Exception:
            pass
    
    print(f"[PLOTS] Saved to {FIGURES_DIR}")


def main():
    """Main execution pipeline."""
    print("="*70)
    print("CROP YIELD PREDICTION SYSTEM")
    print("Based on: Abdel-salam et al. (2024)")
    print("="*70)
    
    # Load/generate dataset
    data = load_dataset()
    feature_cols = get_feature_columns(data)
    X = data[feature_cols].values
    y = data[TARGET_COLUMN].values
    
    print(f"\nDataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target: {TARGET_COLUMN} (mean={y.mean():.1f}, std={y.std():.1f})")
    
    # TASK 1: Baseline
    task1_results, task1_preds, task1_df = run_task1_baseline(X, y, feature_cols)
    
    # TASK 2: Paper's Method
    task2_results, task2_preds, task2_df, fs_info, opt_results = run_task2_paper_method(X, y, feature_cols)
    
    # TASK 3: Improvements
    task3_results, task3_preds, task3_df = run_task3_improvements(
        X, y, feature_cols,
        task2_features=fs_info.get("rfe_features"),
    )
    
    # TASK 4: Comprehensive Comparison
    master_df = run_task4_comparison(task1_results, task2_results, task3_results)
    
    # Generate all plots
    all_preds = {**task1_preds, **task2_preds, **task3_preds}
    all_results = {}
    for d in [task1_results, task2_results, task3_results]:
        all_results.update(d)
    generate_plots(all_preds, all_results)
    
    # Save convergence curves if available
    if opt_results:
        conv_dict = {k: v["convergence"] for k, v in opt_results.items() if "convergence" in v}
        if conv_dict:
            plot_convergence_curves(conv_dict)
    
    print("\n" + "="*70)
    print("ALL TASKS COMPLETE")
    print("="*70)
    print(f"Results: {RESULTS_DIR}")
    print(f"Figures: {FIGURES_DIR}")
    
    return master_df


if __name__ == "__main__":
    master_df = main()
