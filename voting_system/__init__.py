"""
Competition Voting System
=========================
A dynamic weight voting system for talent competitions (e.g., DWTS).
Balances fan votes and judge scores with a time-varying weight that
transitions from "excitement" (early season) to "fairness" (late season).

Model:
    omega_scheduled(t) = w_exciting * (1 - sigmoid(alpha * (t - t0)))
    penalty(t) = gamma * sigmoid(k * (special_ratio - 0.1))
    omega(t) = max(0, omega_scheduled(t) - penalty(t))
"""

from .data import load_competition_data, preprocess
from .estimation import estimate_fan_votes
from .weights import DynamicWeightSystem
from .optimize import optimize_weights
from .visualize import plot_all, plot_weight_evolution, plot_loss_curve

__version__ = "1.0.0"
__all__ = [
    "load_competition_data",
    "preprocess",
    "estimate_fan_votes",
    "DynamicWeightSystem",
    "optimize_weights",
    "plot_all",
    "plot_weight_evolution",
    "plot_loss_curve",
]
