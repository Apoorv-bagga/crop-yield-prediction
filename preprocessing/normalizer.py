"""
Data Normalization Module.

Implements Z-score normalization (as per paper) and alternative scaling methods
for comparison in Task 3.

WHAT: Z-score Normalization (StandardScaler)
WHY: Features have different scales (e.g., temperature 20-40°C vs precipitation 
     50-1500mm). Without normalization, features with larger magnitudes dominate
     distance-based algorithms like SVR and KNN.
HOW: z = (x - μ) / σ where μ is the mean and σ is the standard deviation.
     After transformation, each feature has mean=0 and std=1.
TRADE-OFFS: 
  + Preserves outlier information (unlike MinMax which compresses them)
  + Works well with SVR, KNN, and gradient-based methods
  - Assumes roughly Gaussian distribution (not always true for agricultural data)
  - Sensitive to outliers in μ and σ computation
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler


class DataNormalizer:
    """
    Handles data normalization with multiple scaling strategies.
    Primary method is Z-score (Standard) scaling as used in the paper.
    """
    
    SCALERS = {
        "zscore": StandardScaler,      # Paper's method: z = (x-μ)/σ
        "minmax": MinMaxScaler,         # Alternative: scales to [0,1]
        "robust": RobustScaler,         # Alternative: uses median & IQR, robust to outliers
    }
    
    def __init__(self, method="zscore"):
        """
        Args:
            method: Scaling method - 'zscore' (default, paper's method), 
                    'minmax', or 'robust'
        """
        if method not in self.SCALERS:
            raise ValueError(f"Unknown method '{method}'. Choose from {list(self.SCALERS.keys())}")
        
        self.method = method
        self.scaler = self.SCALERS[method]()
        self.is_fitted = False
        self.feature_names = None
    
    def fit(self, X):
        """Fit the scaler on training data."""
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X = X.values
        self.scaler.fit(X)
        self.is_fitted = True
        return self
    
    def transform(self, X):
        """Transform data using the fitted scaler."""
        if not self.is_fitted:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        
        is_df = isinstance(X, pd.DataFrame)
        cols = X.columns.tolist() if is_df else self.feature_names
        
        X_scaled = self.scaler.transform(X.values if is_df else X)
        
        if cols is not None:
            return pd.DataFrame(X_scaled, columns=cols, 
                              index=X.index if is_df else None)
        return X_scaled
    
    def fit_transform(self, X):
        """Fit and transform in one step."""
        self.fit(X)
        return self.transform(X)
    
    def inverse_transform(self, X):
        """Reverse the scaling transformation."""
        is_df = isinstance(X, pd.DataFrame)
        cols = X.columns.tolist() if is_df else self.feature_names
        
        X_orig = self.scaler.inverse_transform(X.values if is_df else X)
        
        if cols is not None:
            return pd.DataFrame(X_orig, columns=cols,
                              index=X.index if is_df else None)
        return X_orig


def normalize_dataset(X_train, X_test, method="zscore"):
    """
    Convenience function to normalize train and test data.
    
    Fits the scaler on training data only (to prevent data leakage),
    then transforms both train and test sets.
    
    Args:
        X_train: Training feature matrix
        X_test: Test feature matrix  
        method: Scaling method ('zscore', 'minmax', 'robust')
    
    Returns:
        X_train_scaled, X_test_scaled, scaler
    """
    normalizer = DataNormalizer(method=method)
    X_train_scaled = normalizer.fit_transform(X_train)
    X_test_scaled = normalizer.transform(X_test)
    
    print(f"[PREPROCESS] Normalized data using {method} method")
    print(f"  Training set: {X_train_scaled.shape}")
    print(f"  Test set: {X_test_scaled.shape}")
    
    return X_train_scaled, X_test_scaled, normalizer
