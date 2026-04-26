"""
Evaluation Metrics and Cross-Validation Module.

Implements all performance metrics from the paper (Equations 18-23)
and the 5-fold forward-chaining cross-validation strategy.
"""

import numpy as np
import pandas as pd
import time
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score, 
    median_absolute_error, mean_absolute_percentage_error
)
from sklearn.model_selection import TimeSeriesSplit


def compute_all_metrics(y_true, y_pred, training_time=0.0):
    """
    Compute all evaluation metrics from the paper.
    
    Metrics (Equations 18-23 from paper):
    1. MAE  = (1/n) Σ|y_j - y'_j|                           (Eq. 18)
    2. MSE  = (1/n) Σ(y_j - y'_j)²                          (Eq. 19)
    3. RMSE = sqrt((1/n) Σ(y_j - y'_j)²)                    (Eq. 20)
    4. R²   = 1 - Σ(y_j - y'_j)² / Σ(y_j - ȳ)²            (Eq. 21)
    5. MAPE = (100/n) Σ|(y_j - y'_j) / y_j|                 (Eq. 22)
    6. MedAE = median(|y_1-ŷ_1|, ..., |y_n-ŷ_n|)           (Eq. 23)
    7. Training Time (seconds)
    
    Args:
        y_true: Actual target values
        y_pred: Predicted values
        training_time: Time taken to train the model (seconds)
    
    Returns:
        dict: Dictionary of metric_name → metric_value
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # Handle edge cases
    if len(y_true) == 0 or len(y_pred) == 0:
        return {k: np.nan for k in ["MAE", "MSE", "RMSE", "R2", "MAPE", "MedAE", "Training_Time"]}
    
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    medae = median_absolute_error(y_true, y_pred)
    
    # MAPE: handle zero values in y_true
    mask = y_true != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan
    
    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "MAPE": round(mape, 2),
        "MedAE": round(medae, 4),
        "Training_Time": round(training_time, 3),
    }


def forward_chaining_cv(model_class, model_params, X, y, n_splits=5, 
                         scaler=None, verbose=True):
    """
    5-fold forward-chaining (expanding window) cross-validation.
    
    WHAT: Forward-Chaining Cross-Validation (TimeSeriesSplit)
    WHY: Standard random K-fold CV is inappropriate for time-series agricultural
         data because it can leak future information into the training set.
         Forward-chaining respects temporal ordering: always train on past,
         predict future.
    HOW: 
      Fold 1: Train on [1..n1], Test on [n1+1..n2]
      Fold 2: Train on [1..n2], Test on [n2+1..n3]
      ...
      Each fold's training set includes all previous data (expanding window).
    TRADE-OFFS:
      + Respects temporal ordering (no data leakage)
      + Training set grows each fold (more data for later folds)
      - Earlier folds have less training data (may be noisy)
      - Not symmetric: first fold results may differ from last fold
    
    Args:
        model_class: Scikit-learn compatible model class
        model_params: Dict of model hyperparameters
        X: Feature matrix (assumed temporally ordered)
        y: Target vector
        n_splits: Number of CV folds (default: 5)
        scaler: Optional scaler to apply per-fold
        verbose: Print fold-level results
    
    Returns:
        avg_metrics: Dict of averaged metrics across all folds
        fold_metrics: List of per-fold metric dicts
        predictions: Dict with 'y_true' and 'y_pred' arrays for last fold
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    fold_metrics = []
    all_y_true = []
    all_y_pred = []
    total_train_time = 0
    
    if isinstance(X, pd.DataFrame):
        X = X.values
    y = np.array(y)
    
    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Apply scaling if provided
        if scaler is not None:
            from preprocessing.normalizer import DataNormalizer
            fold_scaler = DataNormalizer(method=scaler)
            X_train = fold_scaler.fit_transform(pd.DataFrame(X_train)).values \
                      if isinstance(X_train, np.ndarray) else fold_scaler.fit_transform(X_train).values
            X_test = fold_scaler.transform(pd.DataFrame(X_test)).values \
                     if isinstance(X_test, np.ndarray) else fold_scaler.transform(X_test).values
        
        # Create and train model
        model = model_class(**model_params)
        
        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        total_train_time += train_time
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Compute metrics
        metrics = compute_all_metrics(y_test, y_pred, train_time)
        fold_metrics.append(metrics)
        
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())
        
        if verbose:
            print(f"  Fold {fold_idx+1}/{n_splits}: "
                  f"R²={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f}, "
                  f"MAE={metrics['MAE']:.4f}, Time={train_time:.3f}s")
    
    # Average metrics across folds
    avg_metrics = {}
    for key in fold_metrics[0].keys():
        values = [fm[key] for fm in fold_metrics if not np.isnan(fm[key])]
        avg_metrics[key] = round(np.mean(values), 4) if values else np.nan
    avg_metrics["Training_Time"] = round(total_train_time, 3)
    
    if verbose:
        print(f"  Average: R²={avg_metrics['R2']:.4f}, RMSE={avg_metrics['RMSE']:.4f}, "
              f"MAE={avg_metrics['MAE']:.4f}")
    
    return avg_metrics, fold_metrics, {
        "y_true": np.array(all_y_true),
        "y_pred": np.array(all_y_pred),
    }


def train_evaluate_model(model_class, model_params, X_train, X_test, 
                          y_train, y_test, model_name="Model"):
    """
    Train a model and evaluate on test set (single split).
    
    Args:
        model_class: Model class to instantiate
        model_params: Dict of hyperparameters
        X_train, X_test: Feature matrices
        y_train, y_test: Target vectors
        model_name: Name for logging
    
    Returns:
        metrics: Dict of all metrics
        model: Trained model instance
        y_pred: Predictions on test set
    """
    model = model_class(**model_params)
    
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    y_pred = model.predict(X_test)
    metrics = compute_all_metrics(y_test, y_pred, train_time)
    
    print(f"[{model_name}] R²={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f}, "
          f"MAE={metrics['MAE']:.4f}, MAPE={metrics['MAPE']:.2f}%, "
          f"Time={train_time:.3f}s")
    
    return metrics, model, y_pred


def results_to_dataframe(results_dict):
    """
    Convert results dictionary to a formatted pandas DataFrame.
    
    Args:
        results_dict: Dict mapping model_name → metrics_dict
    
    Returns:
        pd.DataFrame with models as rows and metrics as columns
    """
    df = pd.DataFrame(results_dict).T
    df.index.name = "Model"
    
    # Reorder columns
    desired_order = ["MAE", "MSE", "RMSE", "R2", "MAPE", "MedAE", "Training_Time"]
    cols = [c for c in desired_order if c in df.columns]
    df = df[cols]
    
    return df
