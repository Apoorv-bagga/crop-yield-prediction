"""
Chaotic Maps Implementation.

Implements 8 one-dimensional chaotic maps used to enhance the COA algorithm
by replacing random number generation with chaotic sequences.

WHAT: Chaotic Maps
WHY: Chaotic sequences are deterministic but non-periodic and ergodic, meaning
     they cover the search space more uniformly than pseudo-random numbers.
     This helps the optimizer explore diverse regions and avoid local optima.
HOW: Each map is a simple iterative equation x_{n+1} = f(x_n) that produces
     values in [0,1] with chaotic behavior (sensitive to initial conditions).
TRADE-OFFS:
  + Better search space coverage than random numbers
  + Deterministic: reproducible results for given initial conditions
  + No extra computational cost (simple arithmetic operations)
  - Sensitive to initial value x0 (some values produce degenerate sequences)
  - Different maps work better for different problem landscapes
"""

import numpy as np


def chebyshev_map(n, x0=0.7):
    """
    Chebyshev Map: x_{n+1} = cos(k * arccos(x_n))
    
    Produces values in [-1, 1], normalized to [0, 1].
    Parameter k controls the degree of the Chebyshev polynomial.
    """
    seq = np.zeros(n)
    x = np.clip(x0, -0.999, 0.999)
    k = 4  # Degree of Chebyshev polynomial
    for i in range(n):
        x = np.cos(k * np.arccos(x))
        seq[i] = (x + 1) / 2  # Normalize to [0, 1]
    return seq


def circle_map(n, x0=0.7, a=0.5, b=0.2):
    """
    Circle Map: x_{n+1} = mod(x_n + b - (a/(2π)) * sin(2π * x_n), 1)
    
    Models phase-locking behavior. Produces values in [0, 1].
    """
    seq = np.zeros(n)
    x = x0
    for i in range(n):
        x = np.mod(x + b - (a / (2 * np.pi)) * np.sin(2 * np.pi * x), 1)
        seq[i] = x
    return seq


def gauss_map(n, x0=0.1):
    """
    Gauss/Mouse Map: x_{n+1} = 1 / (x_n mod 1) if x_n ≠ 0, else 0
    
    Also known as the Gauss iterated map. Produces values in [0, 1].
    """
    seq = np.zeros(n)
    x = x0
    for i in range(n):
        if abs(x) < 1e-10:
            x = 0.1  # Reset to avoid division by zero
        x = 1.0 / x - np.floor(1.0 / x)
        if abs(x) < 1e-10:
            x = np.random.uniform(0.01, 0.99)  # Avoid fixed point
        seq[i] = x
    return seq


def logistic_map(n, x0=0.7, r=4.0):
    """
    Logistic Map: x_{n+1} = r * x_n * (1 - x_n)
    
    The most well-known chaotic map. For r=4, fully chaotic behavior.
    Produces values in [0, 1].
    """
    seq = np.zeros(n)
    x = x0
    for i in range(n):
        x = r * x * (1 - x)
        seq[i] = x
    return seq


def sine_map(n, x0=0.7, a=4.0):
    """
    Sine Map: x_{n+1} = (a/4) * sin(π * x_n)
    
    Simple chaotic map based on sine function. For a=4, fully chaotic.
    Produces values in [0, 1].
    """
    seq = np.zeros(n)
    x = x0
    for i in range(n):
        x = (a / 4) * np.sin(np.pi * x)
        seq[i] = x
    return seq


def singer_map(n, x0=0.7, mu=1.07):
    """
    Singer Map: x_{n+1} = μ * (7.86*x - 23.31*x² + 28.75*x³ - 13.3*x⁴)
    
    Higher-order polynomial chaotic map with rich dynamics.
    Produces values approximately in [0, 1].
    """
    seq = np.zeros(n)
    x = x0
    for i in range(n):
        x = mu * (7.86 * x - 23.31 * x**2 + 28.75 * x**3 - 13.3 * x**4)
        x = np.clip(x, 0, 1)  # Ensure bounded
        if abs(x) < 1e-10 or abs(x - 1) < 1e-10:
            x = np.random.uniform(0.1, 0.9)
        seq[i] = x
    return seq


def sinusoidal_map(n, x0=0.7, a=2.3):
    """
    Sinusoidal Map: x_{n+1} = a * x_n² * sin(π * x_n)
    
    Combines quadratic and sinusoidal nonlinearities.
    Produces values in [0, 1].
    """
    seq = np.zeros(n)
    x = x0
    for i in range(n):
        x = a * x**2 * np.sin(np.pi * x)
        x = np.clip(abs(x), 0.001, 0.999)
        seq[i] = x
    return seq


def tent_map(n, x0=0.7, r=0.7):
    """
    Tent Map: x_{n+1} = x/r if x < r, else (1-x)/(1-r)
    
    Piecewise linear chaotic map. Simple but effective.
    Produces values in [0, 1].
    """
    seq = np.zeros(n)
    x = x0
    for i in range(n):
        if x < r:
            x = x / r
        else:
            x = (1 - x) / (1 - r)
        x = np.clip(x, 0.001, 0.999)
        seq[i] = x
    return seq


# Dictionary of all chaotic maps for easy iteration
CHAOTIC_MAPS = {
    "chebyshev": chebyshev_map,
    "circle": circle_map,
    "gauss": gauss_map,
    "logistic": logistic_map,
    "sine": sine_map,
    "singer": singer_map,
    "sinusoidal": sinusoidal_map,
    "tent": tent_map,
}


def generate_chaotic_population(n_agents, dim, lb, ub, map_name="logistic", x0=0.7):
    """
    Generate initial population using a chaotic map instead of random numbers.
    
    Args:
        n_agents: Number of agents in population
        dim: Dimensionality of each agent
        lb: Lower bounds (array of length dim)
        ub: Upper bounds (array of length dim)
        map_name: Name of chaotic map to use
        x0: Initial value for chaotic map
    
    Returns:
        population: Array of shape (n_agents, dim) with values in [lb, ub]
    """
    lb = np.array(lb)
    ub = np.array(ub)
    
    chaotic_func = CHAOTIC_MAPS.get(map_name, logistic_map)
    total_values = n_agents * dim
    
    # Generate chaotic sequence
    chaotic_seq = chaotic_func(total_values, x0)
    
    # Reshape and scale to bounds
    population = chaotic_seq.reshape(n_agents, dim)
    population = lb + population * (ub - lb)
    
    return population
