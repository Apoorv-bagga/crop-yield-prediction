# Crop Yield Prediction System — Teacher's Notes

## WHAT / WHY / HOW / TRADE-OFFS for Every Technique

---

## 1. Data Preprocessing

### 1.1 Z-Score Normalization (StandardScaler)

**WHAT**: Transforms each feature to have mean=0 and standard deviation=1 using the formula:
```
z = (x - mu) / sigma
```

**WHY**: Features in the dataset have vastly different scales. For example, Precipitation ranges from 50-1500 mm while Soil pH ranges from 4.5-9.0. Without normalization, distance-based algorithms (SVR, KNN) are dominated by large-magnitude features, making small-scale but important features (like pH) invisible to the model.

**HOW**: 
1. Compute mean and std from the **training set only** (to prevent data leakage)
2. Transform both training and test sets using training statistics
3. `z_i = (x_i - mean_train) / std_train`

**TRADE-OFFS**:
| Pro | Con |
|-----|-----|
| Preserves outlier information | Assumes roughly Gaussian distribution |
| Works well with SVR, KNN, neural nets | Sensitive to outliers in mean/std computation |
| Simple, fast, invertible | Not bounded (unlike MinMax [0,1]) |

---

### 1.2 K-Means Clustering on Features (KM-CFS)

**WHAT**: Groups the 45 features into k clusters (k=8, 10, 12) by treating features as data points and samples as dimensions. Then ranks features within each cluster using Correlation-based Feature Selection (CFS).

**WHY**: With 45 features, many are correlated (e.g., Pre-monsoon and Post-monsoon ion concentrations). KM-CFS discovers these natural groupings and selects the most representative feature from each group, reducing redundancy without losing coverage of distinct information types.

**HOW**:
1. **Transpose** the data matrix: features become "samples" (45 points in 500-dimensional space)
2. Apply K-Means with k=8, 10, 12
3. Within each cluster, compute CFS merit for each feature:
   ```
   Merit_s = (k * r_cf) / sqrt(k + k*(k-1) * r_ff)
   ```
   - r_cf = average |correlation(feature, target)|
   - r_ff = average |correlation(feature_i, feature_j)| within cluster
4. Select top-N features per cluster (default N=3)

**TRADE-OFFS**:
| Pro | Con |
|-----|-----|
| Unsupervised — discovers hidden feature structure | k is a hyperparameter that needs tuning |
| Removes redundancy within groups | Assumes linear correlations (Pearson) |
| Ensures all feature types are represented | Transposing data is non-standard |

---

## 2. Feature Selection

### 2.1 Fisher Score (Filter Method)

**WHAT**: Measures the discriminative power of each feature by computing the ratio of between-class variance to within-class variance. High Fisher Score = feature separates target value groups well.

**WHY**: Fast pre-screening to eliminate clearly irrelevant features before the expensive RFE wrapper step. Captures features that partition the target into distinct groups.

**HOW**: 
1. Discretize continuous target into n_bins equal-frequency bins
2. For each feature j:
   ```
   Fisher(j) = sum_c [n_c * (mu_jc - mu_j)^2] / sum_c [n_c * sigma_jc^2]
   ```
3. Select top 10% features -> fs1

**TRADE-OFFS**:
| Pro | Con |
|-----|-----|
| Very fast (O(n*d)) | Evaluates features independently |
| No model training needed | Discretization loses information |
| Good at finding strongly discriminative features | Only captures linear separability |

---

### 2.2 Mutual Information Gain (MIG) (Filter Method)

**WHAT**: Measures the statistical dependence between each feature and the target using information-theoretic MI:
```
MI(X;Y) = integral p(x,y) * log[p(x,y) / (p(x)*p(y))] dx dy
```

**WHY**: Captures **non-linear** dependencies that Fisher Score misses. MI = 0 if and only if X and Y are statistically independent.

**HOW**: Uses k-nearest neighbor distance estimation (Kraskov estimator) via `sklearn.feature_selection.mutual_info_regression`. Select top 10% -> fs2.

**TRADE-OFFS**:
| Pro | Con |
|-----|-----|
| Captures non-linear relationships | Stochastic — results vary slightly |
| Distribution-free | More computationally expensive |
| Theoretically principled | k-NN estimation can be noisy for small n |

---

### 2.3 FMIG-RFE Hybrid (Wrapper Method)

**WHAT**: The paper's signature feature selection approach combining:
1. Fisher Score filter -> fs1
2. MI Gain filter -> fs2
3. **Intersection**: fs = fs1 intersection fs2 (consensus features)
4. **RFE** with Random Forest wrapper on fs

**WHY**: The consensus approach (intersection) ensures only features validated by BOTH linear (Fisher) and non-linear (MI) methods survive. This dramatically reduces false positives. RFE then further refines by considering feature interactions.

**HOW**:
- RFE recursively removes the least important feature (by RF feature_importances_) and re-trains until reaching the target number
- Each iteration costs one full RF training

**TRADE-OFFS**:
| Pro | Con |
|-----|-----|
| More robust than single-method FS | Intersection can be empty (union fallback needed) |
| Captures both linear and non-linear relevance | Multiple hyperparameters |
| RFE considers feature interactions | Computationally expensive |

---

## 3. Machine Learning Models

### 3.1 Support Vector Regression (SVR)

**WHAT**: Fits a hyperplane in kernel-transformed feature space that contains most training points within an epsilon-tube. The RBF kernel maps data to infinite-dimensional space.

**WHY**: SVR is the paper's primary model. It's effective for medium-sized datasets and handles non-linear relationships through the kernel trick.

**Key Hyperparameters**:
- **C** (penalty): Higher C = stricter fitting (less tolerance for errors). Too high = overfitting.
- **gamma** (RBF bandwidth): Higher gamma = more local influence per training point. Too high = overfitting.
- **epsilon**: Width of the "no-penalty" tube.

**TRADE-OFFS**:
| Pro | Con |
|-----|-----|
| Strong theoretical foundation (margin maximization) | Doesn't scale to large datasets |
| Effective with small-to-medium data | Sensitive to C and gamma |
| Kernel trick handles non-linearity | No built-in feature importance |

---

### 3.2 Random Forest (RF)

**WHAT**: Ensemble of decision trees, each trained on a bootstrap sample with random feature subsets. Final prediction = average of all trees.

**WHY**: Robust baseline. Handles non-linearity, feature interactions, and mixed data types. Built-in feature importance.

**TRADE-OFFS**:
| Pro | Con |
|-----|-----|
| Low risk of overfitting | Can struggle with extrapolation |
| Built-in feature importance | Slower inference than single tree |
| No scaling required | Memory intensive for many trees |

---

### 3.3 Gradient Boosting (GB), XGBoost, LightGBM, CatBoost

**WHAT**: Sequential ensemble where each tree corrects the residual errors of the previous trees. XGBoost adds regularization, LightGBM uses histogram-based splitting for speed, CatBoost handles categorical features natively.

**WHY**: These are consistently the top performers on tabular data. Our results confirm: Gradient Boosting achieves R^2=0.71 in baseline, and Optuna-tuned XGBoost reaches R^2=0.80.

**TRADE-OFFS**:
| Pro | Con |
|-----|-----|
| State-of-the-art tabular performance | More hyperparameters to tune |
| Handles non-linearity and interactions | Can overfit with too many trees |
| Fast (especially LightGBM) | Sequential training (not easily parallelized) |

---

### 3.4 Stacking Ensemble

**WHAT**: Trains multiple diverse base models (SVR, RF, XGBoost), then uses their predictions as features for a meta-learner (Ridge regression).

**WHY**: Different models capture different patterns. Stacking combines their strengths while a regularized meta-learner prevents overfitting.

**TRADE-OFFS**:
| Pro | Con |
|-----|-----|
| Combines diverse model strengths | Computationally expensive (trains N+1 models) |
| Often outperforms individual models | Complex pipeline |
| Ridge meta-learner prevents overfitting | Diminishing returns with similar base models |

---

## 4. Optimization Algorithms

### 4.1 ICOA (Improved Crayfish Optimization Algorithm)

**WHAT**: Metaheuristic inspired by crayfish behavior, enhanced with chaotic maps (diverse initialization) and Levy flights (escape local optima). Optimizes SVR's C and gamma parameters.

**WHY**: The paper's proposed optimization method. Metaheuristics can search non-convex, discontinuous landscapes that grid/random search handle poorly.

**Phases**:
1. **Summer Resort** (exploration): Crayfish move toward shaded areas (promising regions)
2. **Competition** (exploration): Crayfish compete for caves (population interaction)
3. **Foraging** (exploitation): Fine-grained local search around food sources

**Enhancements**:
- **Chaotic maps**: Replace random initialization with deterministic but non-periodic sequences (Logistic, Tent, etc.) for better coverage
- **Levy flights**: Heavy-tailed random walks with occasional long jumps to escape local optima

**TRADE-OFFS**:
| Pro | Con |
|-----|-----|
| Global search capability | Slow for low-dimensional problems |
| No gradient needed | Many meta-hyperparameters |
| Chaotic init improves diversity | Stochastic results |

---

### 4.2 Optuna TPE (Tree-structured Parzen Estimator)

**WHAT**: Bayesian optimization that models P(parameters | good_results) and P(parameters | bad_results) using kernel density estimation, then samples candidates that maximize the ratio.

**WHY**: More sample-efficient than ICOA for low-dimensional hyperparameter spaces (2 parameters). In our experiments, Optuna consistently matched or beat ICOA.

**TRADE-OFFS**:
| Pro | Con |
|-----|-----|
| Sample-efficient | May miss distant optima |
| Built-in pruning of bad trials | Assumes smoother landscape |
| Easy API with automatic logging | Less exploration than metaheuristics |

---

## 5. Cross-Validation

### 5.1 Forward-Chaining (TimeSeriesSplit)

**WHAT**: Instead of random K-fold splits, data is split respecting temporal order:
```
Fold 1: Train on [1..n1],   Test on [n1+1..n2]
Fold 2: Train on [1..n2],   Test on [n2+1..n3]
...
```

**WHY**: Agricultural data is temporal (crop yields change over years due to climate trends, soil degradation, improved practices). Random splitting would leak future information into training, giving falsely optimistic results.

**TRADE-OFFS**:
| Pro | Con |
|-----|-----|
| No temporal data leakage | First folds have very little training data |
| Mimics real deployment (predict future) | Not symmetric across folds |
| Growing training set per fold | May underestimate performance vs random CV |

---

## 6. Evaluation Metrics

| Metric | Formula | Interpretation |
|--------|---------|---------------|
| MAE | mean(abs(y - y_hat)) | Average absolute error in kg/ha |
| MSE | mean((y - y_hat)^2) | Penalizes large errors more |
| RMSE | sqrt(MSE) | Same units as target, interpretable |
| R^2 | 1 - SS_res / SS_tot | Proportion of variance explained (1 = perfect) |
| MAPE | 100 * mean(abs((y-y_hat)/y)) | Percentage error (scale-independent) |
| MedAE | median(abs(y - y_hat)) | Robust to outliers (unlike MAE) |

**Key insight**: R^2 is the primary metric for comparison with the paper. RMSE gives intuition about typical prediction error in kg/ha. MAPE provides scale-independent comparison.

---

## 7. Key Results

| Rank | Model | R^2 | RMSE | Improvement over Paper |
|------|-------|-----|------|----------------------|
| 1 | Optuna-XGBoost | **0.803** | 248.7 | **+40.4%** |
| 2 | LightGBM (tuned) | 0.760 | 274.2 | +32.9% |
| 3 | CatBoost (tuned) | 0.725 | 293.9 | +26.7% |
| 4 | XGBoost (tuned) | 0.723 | 295.1 | +26.4% |
| 5 | Stacking Ensemble | 0.714 | 299.7 | +24.8% |
| 6 | Gradient Boosting | 0.713 | 310.9 | +24.7% |
| Paper Benchmark | ICOA-SVR | 0.572 | — | — |

**Key finding**: Modern gradient boosting methods with Bayesian hyperparameter optimization significantly outperform the paper's ICOA-optimized SVR approach. The **Optuna-XGBoost** combination achieves a 40.4% relative improvement in R^2.

---

## 8. Lessons Learned

1. **Feature selection helps but isn't always critical**: Baseline models with all 45 features (R^2=0.71 for GB) already beat the paper's selected-feature ICOA-SVR (R^2=0.572). This suggests the paper's feature selection may have been too aggressive.

2. **Optimization matters more for SVR than for tree models**: SVR is highly sensitive to C and gamma — wrong values give R^2 near 0. Tree-based models are more robust to default hyperparameters.

3. **Ensemble methods have diminishing returns**: Stacking (R^2=0.714) barely beats the best single model (GB at 0.713 baseline), suggesting the base models are too similar.

4. **MLP struggles without tuning**: The MLP Neural Net gave R^2=-2.0, showing that neural networks need careful architecture search for small tabular datasets. They're not a drop-in replacement for tree models on structured data.

5. **Optuna > ICOA for low-dimensional optimization**: For 2-parameter SVR tuning, Bayesian optimization (Optuna TPE) is more sample-efficient than the bio-inspired ICOA.
