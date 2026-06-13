"""Gradient-based optimization of dynamic weight parameters.

Optimizes alpha, gamma, and k to balance:
- Fairness: fewer special stars in late season
- Rationality: weights should monotonically decrease and approach zero
"""

import numpy as np
import pandas as pd

from .weights import (
    DynamicWeightSystem,
    compute_special_ratio,
    ranks_from_scores,
)


def compute_metrics(
    system: DynamicWeightSystem,
    vote_df: pd.DataFrame,
) -> dict:
    """Evaluate the dynamic weight system on fairness, excitement, and rationality.

    Returns
    -------
    dict
        Keys: fairness, excitement, rationality, early_special, late_special
    """
    t0 = system.t0
    epsilon = int(system.epsilon)
    early_special = 0
    late_special = 0
    early_total = 0
    late_total = 0

    # Track weights for monotonicity check
    season_omegas: dict[int, list[float]] = {}

    for (season, week), group in vote_df.groupby(["season", "week"]):
        n = len(group)
        if n < 3:
            continue

        n_elim = int(group["eliminated"].sum())
        if n_elim == 0:
            continue

        # Determine current weight
        w_val = compute_current_weight(system, vote_df, season, week)

        if season not in season_omegas:
            season_omegas[season] = []
        season_omegas[season].append(w_val)

        fan_vote = group["fan_vote"].values
        judge_share = group["judge_share"].values
        combined = w_val * fan_vote + (1 - w_val) * judge_share
        would_elim = set(np.argsort(combined)[:n_elim])

        fan_rank = ranks_from_scores(fan_vote)
        judge_rank = ranks_from_scores(judge_share)

        for i in range(n):
            if i not in would_elim:
                is_special = abs(fan_rank[i] - judge_rank[i]) >= epsilon
                if week <= t0:
                    early_total += 1
                    if is_special:
                        early_special += 1
                else:
                    late_total += 1
                    if is_special:
                        late_special += 1

    # Fairness: penalize late-season special stars
    fairness = 1.0 / (1.0 + late_special / max(late_total, 1) * 10)

    # Excitement: reward early-season special stars
    excitement = early_special / max(early_total, 1)

    # Rationality: penalize non-monotonic weights and non-zero final weights
    mono_penalty = 0.0
    end_penalty = 0.0
    for omegas in season_omegas.values():
        for i in range(1, len(omegas)):
            if omegas[i] > omegas[i - 1]:
                mono_penalty += (omegas[i] - omegas[i - 1]) ** 2
        if omegas:
            end_penalty += omegas[-1] ** 2

    rationality = 1.0 / (1.0 + mono_penalty * 10 + end_penalty * 5)

    return {
        "fairness": fairness,
        "excitement": excitement,
        "rationality": rationality,
        "early_special": early_special,
        "late_special": late_special,
    }


def compute_current_weight(
    system: DynamicWeightSystem,
    vote_df: pd.DataFrame,
    season: int,
    target_week: int,
) -> float:
    """Compute the effective weight at a given week by simulating from week 1."""
    season_df = vote_df[vote_df["season"] == season]
    current_omega = system.w_exciting

    for week in sorted(season_df["week"].unique()):
        if week > target_week:
            break
        week_df = season_df[season_df["week"] == week]
        sr = compute_special_ratio(week_df, current_omega, system.epsilon)
        omega_target = max(0.0, system.omega_scheduled(week) - system.penalty(sr))
        if week == target_week:
            return omega_target
        current_omega = omega_target

    return current_omega


def compute_loss(
    system: DynamicWeightSystem,
    vote_df: pd.DataFrame,
    lambda1: float = 1.0,
    lambda2: float = 0.3,
) -> tuple[float, dict, float]:
    """Compute optimization loss.

    Score = lambda1 * fairness + lambda2 * rationality
    Loss  = 1 - Score (minimized)

    Note: excitement is NOT in the loss — it is a descriptive metric.
    The system naturally produces excitement in the early phase via w_exciting.
    """
    metrics = compute_metrics(system, vote_df)
    score = lambda1 * metrics["fairness"] + lambda2 * metrics["rationality"]
    loss = 1.0 - score
    return loss, metrics, score


def optimize_weights(
    system: DynamicWeightSystem,
    vote_df: pd.DataFrame,
    n_iter: int = 100,
    lr: float = 0.05,
    lambda1: float = 1.0,
    lambda2: float = 0.3,
    verbose: bool = True,
) -> list[dict]:
    """Optimize alpha, gamma, k via finite-difference gradient descent.

    Parameters
    ----------
    system : DynamicWeightSystem
        System to optimize (modified in-place).
    vote_df : pd.DataFrame
        Fan vote estimates.
    n_iter : int
        Number of gradient descent iterations.
    lr : float
        Initial learning rate.
    lambda1 : float
        Weight for fairness in the objective.
    lambda2 : float
        Weight for rationality in the objective.
    verbose : bool
        Whether to print progress.

    Returns
    -------
    list[dict]
        History of parameters and metrics at each iteration.
    """
    delta = 0.02
    param_names = ["alpha", "gamma", "k"]
    bounds = {
        "alpha": (0.05, 3.0),
        "gamma": (0.0, 1.0),
        "k": (1.0, 30.0),
    }
    history = []

    if verbose:
        header = f"{'Iter':>5s}  {'Loss':>8s}  {'Score':>8s}  {'Fair':>8s}  {'Rati':>8s}  {'Early':>6s}  {'Late':>6s}"
        print(f"\n  Optimizing (t0={system.t0}, eps={system.epsilon}):")
        print(f"  {'-' * len(header)}")
        print(f"  {header}")
        print(f"  {'-' * len(header)}")

    for it in range(n_iter):
        loss, metrics, score = compute_loss(system, vote_df, lambda1, lambda2)
        history.append({
            "iter": it,
            "loss": loss,
            "score": score,
            **metrics,
            **system.get_params(),
        })

        if verbose and it % 10 == 0:
            print(
                f"  {it:5d}  {loss:8.4f}  {score:8.4f}  "
                f"{metrics['fairness']:8.4f}  {metrics['rationality']:8.4f}  "
                f"{metrics['early_special']:6d}  {metrics['late_special']:6d}"
            )

        # Finite-difference gradients
        grads = {}
        for p in param_names:
            old = getattr(system, p)
            system.set_param(p, old + delta)
            lp, _, _ = compute_loss(system, vote_df, lambda1, lambda2)
            system.set_param(p, old - delta)
            lm, _, _ = compute_loss(system, vote_df, lambda1, lambda2)
            system.set_param(p, old)
            grads[p] = (lp - lm) / (2 * delta)

        # Update with clipping
        for p in param_names:
            old = getattr(system, p)
            new = old - lr * grads[p]
            lo, hi = bounds[p]
            system.set_param(p, np.clip(new, lo, hi))

        # Learning rate decay
        if it > 0 and it % 25 == 0:
            lr *= 0.8

    # Final evaluation
    loss, metrics, score = compute_loss(system, vote_df, lambda1, lambda2)
    history.append({
        "iter": n_iter,
        "loss": loss,
        "score": score,
        **metrics,
        **system.get_params(),
    })

    if verbose:
        print(f"  {'-' * len(header)}")
        print(
            f"  FINAL  {loss:8.4f}  {score:8.4f}  "
            f"{metrics['fairness']:8.4f}  {metrics['rationality']:8.4f}  "
            f"{metrics['early_special']:6d}  {metrics['late_special']:6d}"
        )

    return history
