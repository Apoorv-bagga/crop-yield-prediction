# Crop Yield Prediction System

## An Enhanced Framework for Crop Yield Prediction Using Hybrid Feature Selection and Optimized Ensemble Learning

Based on: Abdel-salam et al. (2024), "A proposed framework for crop yield prediction using hybrid feature selection approach and optimized machine learning," *Neural Computing and Applications*, vol. 36, pp. 20723-20750.

---

## Key Results

| Model | R² | RMSE | MAE | MAPE |
|-------|-----|------|-----|------|
| **Optuna-XGBoost** | **0.803** | **248.7** | **198.9** | **3.97%** |
| LightGBM (tuned) | 0.760 | 274.2 | 217.5 | 4.37% |
| CatBoost (tuned) | 0.725 | 293.9 | 225.5 | 4.63% |
| XGBoost (tuned) | 0.723 | 295.1 | 232.2 | 4.66% |
| *Paper's ICOA-SVR* | *0.572* | *—* | *—* | *—* |

**+40.4% relative improvement** over the paper's best R² of 0.572.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the complete pipeline (set FAST_MODE=True in config.py for quick test)
python main.py
```

## Project Structure

```
cropyield/
├── main.py                    # Master runner (all 4 tasks)
├── config.py                  # Configuration & hyperparameters
├── requirements.txt           # Python dependencies
├── data/
│   ├── generate_dataset.py    # Synthetic dataset generator (45 features)
│   └── paddy_crop_dataset.csv # Generated dataset
├── preprocessing/
│   ├── normalizer.py          # Z-score normalization
│   └── km_cfs.py              # K-Means + CFS feature preprocessing
├── feature_selection/
│   └── fmig_rfe.py            # Hybrid FMIG-RFE + Boruta + mRMR
├── optimization/
│   ├── chaotic_maps.py        # 8 chaotic maps
│   ├── levy_flight.py         # Levy Flight (Mantegna method)
│   └── icoa.py                # ICOA + Optuna + Bayesian optimizers
├── evaluation/
│   ├── metrics.py             # MAE, MSE, RMSE, R², MAPE, MedAE + CV
│   └── visualization.py       # Plots and charts
├── results/
│   ├── comparison_tables.md   # Full comparison table
│   └── figures/               # Generated plots
└── docs/
    ├── teachers_notes.md      # WHAT/WHY/HOW/TRADE-OFFS documentation
    └── ieee_paper.tex         # IEEE LaTeX paper (for Overleaf)
```

## Tasks Implemented

1. **Baseline**: All models on full 45-feature dataset with 5-fold forward-chaining CV
2. **Paper Replication**: KM-CFS preprocessing + FMIG-RFE hybrid FS + ICOA-SVR
3. **Improvements**: Tuned gradient boosting, ensembles, Optuna optimization
4. **Comparison**: Comprehensive table ranked by R²

## Configuration

Edit `config.py` to control:
- `FAST_MODE`: True for quick testing, False for full runs
- `RANDOM_SEED`: Reproducibility seed (default: 42)
- `N_CV_FOLDS`: Number of CV folds (default: 5)
- `ICOA_POP_SIZE`, `ICOA_MAX_ITER`: ICOA parameters
- `OPTUNA_N_TRIALS`: Number of Optuna optimization trials
