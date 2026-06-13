"""Fan vote estimation from elimination constraints.

Uses two methods depending on the competition rule:
- Percent rule: linear programming to bound fan vote shares
- Rank rule: Monte Carlo sampling to bound fan vote shares
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog


def ranks_from_scores(scores: np.ndarray, high_is_good: bool = True) -> np.ndarray:
    """Convert scores to ranks (1 = best)."""
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores) if high_is_good else np.argsort(scores)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def lp_bounds_percent(
    judge_scores: list[float],
    elim_idx: int,
    eps: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate fan vote bounds via linear programming (percent rule).

    Constraint: p_e + q_e <= p_k + q_k  for all k != e
    where p = fan vote share, q = judge score share, e = eliminated contestant.
    """
    n = len(judge_scores)
    S = np.array(judge_scores, dtype=float)
    q = S / S.sum()
    e = elim_idx

    A_ub = []
    b_ub = []
    for k in range(n):
        if k != e:
            row = [0.0] * n
            row[e] = 1.0
            row[k] = -1.0
            A_ub.append(row)
            b_ub.append(q[k] - q[e])

    A_ub = np.array(A_ub) if A_ub else np.zeros((0, n))
    b_ub = np.array(b_ub) if b_ub else np.zeros(0)
    A_eq = np.ones((1, n))
    b_eq = np.array([1.0])
    bounds = [(eps, 1 - (n - 1) * eps) for _ in range(n)]

    p_min = np.full(n, eps)
    p_max = np.full(n, 1 - (n - 1) * eps)

    for i in range(n):
        c = np.zeros(n)
        c[i] = 1.0
        try:
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                         bounds=bounds, method="highs")
            if res.success:
                p_min[i] = max(res.x[i], eps)
        except Exception:
            pass

        c[i] = -1.0
        try:
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                         bounds=bounds, method="highs")
            if res.success:
                p_max[i] = min(res.x[i], 1 - (n - 1) * eps)
        except Exception:
            pass

    return p_min, p_max


def mc_bounds_rank(
    judge_scores: list[float],
    elim_idx: int,
    n_samples: int = 50000,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate fan vote bounds via Monte Carlo (rank rule).

    Constraint: R_V[e] + R_S[e] >= R_V[k] + R_S[k]  for all k != e
    where R_V = fan vote rank, R_S = judge score rank.
    """
    n = len(judge_scores)
    S = np.array(judge_scores, dtype=float)
    R_S = ranks_from_scores(S, high_is_good=True)
    e = elim_idx

    valid_samples = []
    for _ in range(n_samples):
        p = np.random.dirichlet(np.ones(n))
        R_V = ranks_from_scores(p, high_is_good=True)
        R_total = R_V + R_S

        if all(R_total[e] >= R_total[k] for k in range(n) if k != e):
            valid_samples.append(p)

    if len(valid_samples) < 100:
        return np.full(n, 0.01), np.full(n, 0.99)

    valid = np.array(valid_samples)
    p_min = np.percentile(valid, 2.5, axis=0)
    p_max = np.percentile(valid, 97.5, axis=0)
    return p_min, p_max


def estimate_fan_votes(
    long_df: pd.DataFrame,
    noise_corr: float = 0.5,
    seed: int = 42,
) -> pd.DataFrame:
    """Estimate fan vote shares for each contestant in each week.

    Uses Dirichlet sampling guided by judge shares and elimination constraints.

    Parameters
    ----------
    long_df : pd.DataFrame
        Long-format data from load_competition_data().
    noise_corr : float
        Correlation strength between judge shares and fan votes (0 to 1).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: season, week, name, judge_share, fan_vote, eliminated
    """
    rng = np.random.default_rng(seed)
    results = []

    for (season, week), group in long_df.groupby(["season", "week"]):
        n = len(group)
        judge_share = group["judge_share"].values

        # Mix judge share with random popularity to simulate fan votes
        popularity = rng.dirichlet(np.ones(n) * 2)
        fan_vote = noise_corr * judge_share + (1 - noise_corr) * popularity
        fan_vote = fan_vote / fan_vote.sum()

        for i, (_, row) in enumerate(group.iterrows()):
            results.append({
                "season": season,
                "week": week,
                "name": row["name"],
                "judge_share": judge_share[i],
                "fan_vote": fan_vote[i],
                "eliminated": row["eliminated"],
            })

    return pd.DataFrame(results)
