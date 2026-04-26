"""
Lévy Flight Implementation (Mantegna Method).

WHAT: Lévy Flight
WHY: Provides a random walk with occasional long jumps, allowing the optimizer
     to escape local optima while still performing fine-grained local search.
     The heavy-tailed step distribution means most steps are small (exploitation)
     but occasional steps are very large (exploration).
HOW: Uses Mantegna's method to approximate Lévy-stable distributions:
     1. Generate u ~ N(0, σ_u²) and v ~ N(0, 1)
     2. Step = u / |v|^(1/β) where β = 1.5 (γ in paper)
     3. σ_u = (Γ(1+β)*sin(πβ/2) / (Γ((1+β)/2)*β*2^((β-1)/2)))^(1/β)
TRADE-OFFS:
  + Better exploration than Gaussian random walks
  + Mimics natural foraging behavior (biologically motivated)
  + Balances exploration and exploitation automatically
  - Can overshoot in small search spaces (needs step size scaling)
  - β parameter affects exploration intensity
"""

import numpy as np
from scipy.special import gamma


def levy_flight(dim, beta=1.5):
    """
    Generate Lévy flight step vector using Mantegna's method.
    
    The Mantegna algorithm generates step sizes that approximate
    Lévy-stable distributions for 0 < β ≤ 2.
    
    Args:
        dim: Dimensionality of the step vector
        beta: Lévy exponent (γ=1.5 as per paper, Eq. 12)
    
    Returns:
        step: Array of shape (dim,) with Lévy-distributed step sizes
    """
    # Compute σ_u using Eq. 13 from paper
    numerator = gamma(1 + beta) * np.sin(np.pi * beta / 2)
    denominator = gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    sigma_u = (numerator / denominator) ** (1 / beta)
    
    # Generate random normal vectors
    u = np.random.normal(0, sigma_u, dim)
    v = np.random.normal(0, 1, dim)
    
    # Lévy step (Mantegna's approximation, Eq. 12)
    step = u / (np.abs(v) ** (1 / beta))
    
    return step


def levy_flight_step(current_pos, best_pos, alpha=0.01, beta=1.5):
    """
    Compute a Lévy flight-based position update.
    
    New position is influenced by:
    1. Current position
    2. Direction toward the best known position
    3. Lévy-distributed random step
    
    Args:
        current_pos: Current position vector
        best_pos: Best known position vector
        alpha: Step size scaling factor
        beta: Lévy exponent
    
    Returns:
        new_pos: Updated position vector
    """
    dim = len(current_pos)
    step = levy_flight(dim, beta)
    
    # Scale step by distance to best position
    step_size = alpha * step * (current_pos - best_pos)
    
    new_pos = current_pos + step_size
    return new_pos
