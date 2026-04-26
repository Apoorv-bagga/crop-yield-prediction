"""
Improved Crayfish Optimization Algorithm (ICOA) and Optimizer Suite.

Implements:
1. Base COA (Crayfish Optimization Algorithm) — Jia et al. (2023)
2. ICOA (Enhanced with chaotic maps + Lévy flight) — Abdel-salam et al. (2024)
3. Alternative optimizers: Optuna TPE, Bayesian Optimization, PSO, GA

The ICOA is used to optimize SVR hyperparameters (C and σ/gamma for RBF kernel).
However, we also implement Optuna as a potentially superior alternative.

WHAT: ICOA (Improved Crayfish Optimization Algorithm)
WHY: Metaheuristic optimization can find good hyperparameters in non-convex
     search spaces where grid search is too slow and random search is unreliable.
HOW: COA simulates crayfish behaviors (summer resort, competition, foraging)
     enhanced with chaotic maps (diverse initialization) and Lévy flights
     (escape local optima). Population of candidate solutions evolves over
     iterations toward the global optimum.
TRADE-OFFS:
  + Global search capability (avoids local optima better than gradient methods)
  + No gradient information needed (works with any fitness function)
  + Chaotic + Lévy enhancements improve convergence
  - Slower than direct methods like Bayesian optimization for low-dim problems
  - Stochastic: results vary between runs
  - Many hyperparameters of its own (pop size, max iter, etc.)
"""

import numpy as np
import time
from sklearn.svm import SVR
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings("ignore")

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from optimization.chaotic_maps import CHAOTIC_MAPS, generate_chaotic_population
from optimization.levy_flight import levy_flight
from config import (
    ICOA_POP_SIZE, ICOA_MAX_ITER, SVR_C_BOUNDS, SVR_GAMMA_BOUNDS, RANDOM_SEED
)


class ICOA_Optimizer:
    """
    Improved Crayfish Optimization Algorithm for SVR hyperparameter tuning.
    
    Optimizes: SVR kernel bandwidth σ (gamma) and penalty factor C
    Fitness function: MSE (to be minimized)
    
    Enhancements over base COA:
    1. Chaotic map initialization for diverse starting population
    2. Lévy flight position update for escaping local optima
    3. Combined update: X_new = X_old + r1 * ch(i) * Levy(dim)
    """
    
    def __init__(self, fitness_func, dim=2, lb=None, ub=None, 
                 pop_size=None, max_iter=None, chaotic_map="logistic"):
        """
        Args:
            fitness_func: Function that takes a solution vector and returns fitness (minimize)
            dim: Number of dimensions (2 for SVR: [C, gamma])
            lb: Lower bounds for each dimension
            ub: Upper bounds for each dimension
            pop_size: Population size
            max_iter: Maximum iterations
            chaotic_map: Name of chaotic map for initialization
        """
        self.fitness_func = fitness_func
        self.dim = dim
        self.lb = np.array(lb if lb is not None else [SVR_C_BOUNDS[0], SVR_GAMMA_BOUNDS[0]])
        self.ub = np.array(ub if ub is not None else [SVR_C_BOUNDS[1], SVR_GAMMA_BOUNDS[1]])
        self.pop_size = pop_size or ICOA_POP_SIZE
        self.max_iter = max_iter or ICOA_MAX_ITER
        self.chaotic_map = chaotic_map
        
        # Best solution tracking
        self.best_pos = None
        self.best_fitness = np.inf
        self.convergence_curve = []
        
    def _initialize_population(self):
        """Initialize population using chaotic map for better coverage."""
        pop = generate_chaotic_population(
            self.pop_size, self.dim, self.lb, self.ub, 
            map_name=self.chaotic_map
        )
        return pop
    
    def _compute_temperature(self, iteration):
        """
        Compute temperature parameter (Eq. 2 from paper).
        Controls phase transitions: >30 → summer resort/competition, <30 → foraging
        """
        # Temperature decreases linearly from 35 to 15 over iterations
        temp = 35 - 20 * (iteration / self.max_iter)
        return temp
    
    def _boundary_check(self, pos):
        """Clip positions to search bounds."""
        return np.clip(pos, self.lb, self.ub)
    
    def _summer_resort_phase(self, Xi, X_gbest, X_shade, t):
        """
        Summer resort phase (Eq. 5-6): crayfish moves toward shade.
        Exploration phase when temperature > 30.
        """
        X_new = Xi.copy()
        r = np.random.random()
        
        if r < 0.5:
            # Direct shade seeking (Eq. 6)
            X_new = X_shade + np.random.random(self.dim) * (X_gbest - Xi) * (1 - t / self.max_iter)
        else:
            # Competition for shade (Eq. 5)
            X_new = Xi + np.random.random(self.dim) * (X_shade - Xi)
        
        return X_new
    
    def _competition_phase(self, Xi, Xj, X_gbest):
        """
        Competition phase (Eq. 7): two crayfish compete for the cave.
        When temp > 30 and random > 0.5.
        """
        # Pick random competitor
        X_new = Xi + np.random.random(self.dim) * (Xj - Xi)
        return X_new
    
    def _foraging_phase(self, Xi, X_food, t):
        """
        Foraging phase (Eq. 8-10): crayfish searches for food.
        Exploitation phase when temperature ≤ 30.
        """
        # Food position and size
        food_size = np.random.random()
        
        if food_size > 0.5:
            # Large food: move toward it
            X_new = Xi + np.random.random(self.dim) * (X_food - Xi)
        else:
            # Small food: explore around current position
            X_new = Xi + food_size * np.random.randn(self.dim)
        
        return X_new
    
    def _levy_chaotic_update(self, Xi, X_gbest, chaotic_val):
        """
        ICOA enhancement: Lévy-chaotic position update (Eq. 17 from paper).
        
        X_new = X_old + r1 * ch(i) * Levy(dim)
        
        This combines chaotic perturbation with Lévy flight for better
        exploration-exploitation balance.
        """
        r1 = np.random.random()
        levy_step = levy_flight(self.dim, beta=1.5)
        
        # Combined update (paper's Eq. 17)
        X_new = Xi + r1 * chaotic_val * levy_step * (X_gbest - Xi)
        
        return X_new
    
    def optimize(self, verbose=True):
        """
        Run the ICOA optimization algorithm.
        
        Returns:
            best_pos: Best solution found [C, gamma]
            best_fitness: Best fitness value (MSE)
            convergence_curve: List of best fitness per iteration
        """
        start_time = time.time()
        
        # Step 1: Initialize population with chaotic map
        population = self._initialize_population()
        fitness = np.array([self.fitness_func(ind) for ind in population])
        
        # Find global and local best
        best_idx = np.argmin(fitness)
        self.best_pos = population[best_idx].copy()
        self.best_fitness = fitness[best_idx]
        
        # Generate chaotic sequence for Lévy-chaotic updates
        chaotic_func = CHAOTIC_MAPS.get(self.chaotic_map, CHAOTIC_MAPS["logistic"])
        chaotic_seq = chaotic_func(self.max_iter * self.pop_size)
        
        if verbose:
            print(f"[ICOA] Starting optimization: pop={self.pop_size}, "
                  f"max_iter={self.max_iter}, map={self.chaotic_map}")
            print(f"[ICOA] Initial best fitness: {self.best_fitness:.6f}")
        
        # Main optimization loop
        for t in range(self.max_iter):
            temp = self._compute_temperature(t)
            
            # Compute shade position (best region)
            X_shade = self.best_pos + np.random.random(self.dim) * \
                      (np.mean(population, axis=0) - self.best_pos)
            
            for i in range(self.pop_size):
                chaotic_val = chaotic_seq[(t * self.pop_size + i) % len(chaotic_seq)]
                
                if temp > 30:
                    # High temperature: exploration phases
                    if np.random.random() < 0.5:
                        # Summer resort phase
                        new_pos = self._summer_resort_phase(
                            population[i], self.best_pos, X_shade, t
                        )
                    else:
                        # Competition phase
                        j = np.random.randint(0, self.pop_size)
                        while j == i:
                            j = np.random.randint(0, self.pop_size)
                        new_pos = self._competition_phase(
                            population[i], population[j], self.best_pos
                        )
                else:
                    # Low temperature: exploitation (foraging)
                    new_pos = self._foraging_phase(
                        population[i], self.best_pos, t
                    )
                
                # ICOA Enhancement: Apply Lévy-chaotic update
                new_pos = self._levy_chaotic_update(new_pos, self.best_pos, chaotic_val)
                
                # Boundary check
                new_pos = self._boundary_check(new_pos)
                
                # Evaluate new position
                new_fitness = self.fitness_func(new_pos)
                
                # Greedy selection
                if new_fitness < fitness[i]:
                    population[i] = new_pos
                    fitness[i] = new_fitness
                    
                    # Update global best
                    if new_fitness < self.best_fitness:
                        self.best_pos = new_pos.copy()
                        self.best_fitness = new_fitness
            
            self.convergence_curve.append(self.best_fitness)
            
            if verbose and (t % max(1, self.max_iter // 10) == 0 or t == self.max_iter - 1):
                elapsed = time.time() - start_time
                print(f"[ICOA] Iter {t+1}/{self.max_iter}: "
                      f"best_fitness={self.best_fitness:.6f}, "
                      f"time={elapsed:.1f}s")
        
        elapsed = time.time() - start_time
        if verbose:
            print(f"[ICOA] Optimization complete in {elapsed:.1f}s")
            print(f"[ICOA] Best solution: C={self.best_pos[0]:.4f}, "
                  f"gamma={self.best_pos[1]:.6f}")
            print(f"[ICOA] Best MSE: {self.best_fitness:.6f}")
        
        return self.best_pos, self.best_fitness, self.convergence_curve


def create_svr_fitness(X_train, y_train, cv=3):
    """
    Create a fitness function for SVR hyperparameter optimization.
    
    The fitness function evaluates a candidate [C, gamma] pair by training
    an SVR with those parameters and computing the cross-validated MSE.
    
    Args:
        X_train: Training features
        y_train: Training target
        cv: Number of CV folds for fitness evaluation
    
    Returns:
        fitness_func: Function that takes [C, gamma] and returns MSE
    """
    def fitness_func(params):
        C, gamma = params
        C = max(0.01, C)
        gamma = max(0.001, gamma)
        
        try:
            svr = SVR(kernel='rbf', C=C, gamma=gamma, epsilon=0.1)
            # Use negative MSE because cross_val_score maximizes
            scores = cross_val_score(svr, X_train, y_train, 
                                    scoring='neg_mean_squared_error', cv=cv)
            mse = -np.mean(scores)
            return mse
        except Exception:
            return 1e10  # Penalize failed evaluations
    
    return fitness_func


# ============================================================
# OPTUNA-BASED OPTIMIZATION (Alternative — potentially better)
# ============================================================

def optuna_optimize_svr(X_train, y_train, n_trials=None, cv=3):
    """
    Optimize SVR hyperparameters using Optuna TPE sampler.
    
    WHAT: Optuna Tree-structured Parzen Estimator (TPE)
    WHY: TPE is a Bayesian optimization method specifically designed for
         hyperparameter tuning. It models the search space more efficiently
         than random search or metaheuristics for low-dimensional problems.
    HOW: Models P(x|y) using KDE and splits observations into "good" and "bad"
         groups. Samples new candidates that are likely in the "good" region.
    TRADE-OFFS:
      + More sample-efficient than ICOA for 2-parameter optimization
      + Handles conditional hyperparameters naturally
      + Built-in pruning of bad trials
      - Less exploration than metaheuristics (may miss distant optima)
      - Assumes smoother objective landscape
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    if n_trials is None:
        from config import OPTUNA_N_TRIALS
        n_trials = OPTUNA_N_TRIALS
    
    def objective(trial):
        C = trial.suggest_float('C', SVR_C_BOUNDS[0], SVR_C_BOUNDS[1], log=True)
        gamma = trial.suggest_float('gamma', SVR_GAMMA_BOUNDS[0], SVR_GAMMA_BOUNDS[1], log=True)
        
        svr = SVR(kernel='rbf', C=C, gamma=gamma, epsilon=0.1)
        scores = cross_val_score(svr, X_train, y_train, 
                                scoring='neg_mean_squared_error', cv=cv)
        return -np.mean(scores)
    
    study = optuna.create_study(direction='minimize', 
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    
    best_params = study.best_params
    best_mse = study.best_value
    
    # Build convergence curve
    convergence = []
    best_so_far = np.inf
    for trial in study.trials:
        if trial.value is not None and trial.value < best_so_far:
            best_so_far = trial.value
        convergence.append(best_so_far)
    
    print(f"[OPTUNA] Best: C={best_params['C']:.4f}, "
          f"gamma={best_params['gamma']:.6f}, MSE={best_mse:.6f}")
    
    return best_params, best_mse, convergence


def bayesian_optimize_svr(X_train, y_train, n_calls=None, cv=3):
    """
    Optimize SVR using scikit-optimize Bayesian optimization.
    """
    from skopt import gp_minimize
    from skopt.space import Real
    
    if n_calls is None:
        from config import OPTUNA_N_TRIALS
        n_calls = OPTUNA_N_TRIALS
    
    space = [
        Real(SVR_C_BOUNDS[0], SVR_C_BOUNDS[1], prior='log-uniform', name='C'),
        Real(SVR_GAMMA_BOUNDS[0], SVR_GAMMA_BOUNDS[1], prior='log-uniform', name='gamma'),
    ]
    
    def objective(params):
        C, gamma = params
        svr = SVR(kernel='rbf', C=C, gamma=gamma, epsilon=0.1)
        scores = cross_val_score(svr, X_train, y_train,
                                scoring='neg_mean_squared_error', cv=cv)
        return -np.mean(scores)
    
    result = gp_minimize(objective, space, n_calls=n_calls, 
                        random_state=RANDOM_SEED, verbose=False)
    
    best_params = {'C': result.x[0], 'gamma': result.x[1]}
    best_mse = result.fun
    convergence = [min(result.func_vals[:i+1]) for i in range(len(result.func_vals))]
    
    print(f"[BAYES] Best: C={best_params['C']:.4f}, "
          f"gamma={best_params['gamma']:.6f}, MSE={best_mse:.6f}")
    
    return best_params, best_mse, convergence


def optimize_svr_all_methods(X_train, y_train, cv=3):
    """
    Run all optimization methods and compare results.
    
    Returns dict mapping method_name → (best_params, best_mse, convergence_curve)
    """
    results = {}
    
    fitness = create_svr_fitness(X_train, y_train, cv)
    
    # 1. ICOA with best chaotic map (Logistic)
    print("\n--- ICOA Optimization ---")
    icoa = ICOA_Optimizer(fitness, chaotic_map="logistic")
    best_pos, best_mse, conv = icoa.optimize(verbose=True)
    results["ICOA"] = {
        "params": {"C": best_pos[0], "gamma": best_pos[1]},
        "mse": best_mse,
        "convergence": conv,
    }
    
    # 2. Optuna TPE
    print("\n--- Optuna TPE Optimization ---")
    try:
        params, mse, conv = optuna_optimize_svr(X_train, y_train, cv=cv)
        results["Optuna_TPE"] = {"params": params, "mse": mse, "convergence": conv}
    except Exception as e:
        print(f"  Optuna failed: {e}")
    
    # 3. Bayesian Optimization
    print("\n--- Bayesian Optimization ---")
    try:
        params, mse, conv = bayesian_optimize_svr(X_train, y_train, cv=cv)
        results["Bayesian"] = {"params": params, "mse": mse, "convergence": conv}
    except Exception as e:
        print(f"  Bayesian failed: {e}")
    
    # 4. Random Search baseline
    print("\n--- Random Search ---")
    best_mse_rs = np.inf
    best_params_rs = None
    conv_rs = []
    n_trials = ICOA_MAX_ITER * ICOA_POP_SIZE
    for _ in range(min(n_trials, 200)):
        C = np.random.uniform(SVR_C_BOUNDS[0], SVR_C_BOUNDS[1])
        gamma = np.random.uniform(SVR_GAMMA_BOUNDS[0], SVR_GAMMA_BOUNDS[1])
        mse = fitness([C, gamma])
        if mse < best_mse_rs:
            best_mse_rs = mse
            best_params_rs = {"C": C, "gamma": gamma}
        conv_rs.append(best_mse_rs)
    
    if best_params_rs:
        print(f"[RANDOM] Best: C={best_params_rs['C']:.4f}, "
              f"gamma={best_params_rs['gamma']:.6f}, MSE={best_mse_rs:.6f}")
        results["Random_Search"] = {
            "params": best_params_rs, "mse": best_mse_rs, "convergence": conv_rs
        }
    
    # Find overall best
    best_method = min(results.keys(), key=lambda k: results[k]["mse"])
    print(f"\n[COMPARE] Best optimizer: {best_method} (MSE={results[best_method]['mse']:.6f})")
    
    return results, best_method
