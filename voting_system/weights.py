"""Dynamic weight system for balancing fan votes and judge scores.

The weight omega(t) determines how much fan votes count vs judge scores
in determining who gets eliminated each week.

omega(t) starts high (exciting phase) and decreases over time (fair phase),
with additional penalty when fan/judge disagreement is high.
"""

import numpy as np
import pandas as pd

from .estimation import ranks_from_scores


class DynamicWeightSystem:
    """Time-varying weight that balances excitement and fairness.

    Parameters
    ----------
    w_exciting : float
        Maximum fan vote weight during the exciting phase (0 to 1).
    t0 : int, optional
        Transition week from excitement to fairness (default 5).
    epsilon : int, optional
        Threshold for "special star" detection: |fan_rank - judge_rank| >= epsilon
        marks a contestant as having unusual fan/judge disagreement.

    Attributes
    ----------
    alpha : float
        Controls how quickly the weight transitions (sigmoid steepness).
    gamma : float
        Penalty coefficient for fan/judge disagreement.
    k : float
        Controls penalty sensitivity to special-star ratio.
    """

    def __init__(
        self,
        w_exciting: float,
        t0: int = 5,
        epsilon: int = 3,
    ):
        if not 0 <= w_exciting <= 1:
            raise ValueError("w_exciting must be between 0 and 1")
        if t0 < 1:
            raise ValueError("t0 must be >= 1")

        self.w_exciting = w_exciting
        self.t0 = t0
        self.epsilon = epsilon

        # Optimizable parameters with defaults
        self.alpha = 0.5   # sigmoid steepness for schedule
        self.gamma = 0.2   # penalty coefficient
        self.k = 5.0       # penalty sensitivity

    def sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid."""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))

    def omega_scheduled(self, week: int) -> float:
        """Scheduled weight before penalty: decreases from w_exciting toward 0."""
        return float(
            self.w_exciting * (1 - self.sigmoid(self.alpha * (week - self.t0)))
        )

    def penalty(self, special_ratio: float) -> float:
        """Penalty term based on fraction of special stars this week."""
        return float(self.gamma * self.sigmoid(self.k * (special_ratio - 0.1)))

    def omega(self, week: int, special_ratio: float) -> float:
        """Effective weight for the given week."""
        return max(0.0, self.omega_scheduled(week) - self.penalty(special_ratio))

    def get_params(self) -> dict:
        """Return all system parameters."""
        return {
            "w_exciting": self.w_exciting,
            "t0": self.t0,
            "epsilon": self.epsilon,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "k": self.k,
        }

    def set_param(self, name: str, value: float) -> None:
        """Set an optimizable parameter (not t0 or epsilon)."""
        if name in ("t0", "epsilon", "w_exciting"):
            raise ValueError(f"Cannot modify fixed parameter: {name}")
        if not hasattr(self, name):
            raise ValueError(f"Unknown parameter: {name}")
        setattr(self, name, value)

    # ------------------------------------------------------------------
    # Convenient setters for optimizer
    # ------------------------------------------------------------------
    def set_alpha(self, v):   self.alpha = v   # noqa: D401
    def set_gamma(self, v):   self.gamma = v   # noqa: D401
    def set_k(self, v):       self.k = v       # noqa: D401


def compute_special_ratio(
    week_df: pd.DataFrame,
    weight: float,
    epsilon: int,
) -> float:
    """Compute fraction of safe contestants with large fan/judge disagreement.

    "Special stars" are contestants who survive elimination despite having
    very different fan rankings and judge rankings.
    """
    n = len(week_df)
    if n < 3:
        return 0.0

    fan_vote = week_df["fan_vote"].values
    judge_share = week_df["judge_share"].values
    n_elim = int(week_df["eliminated"].sum())
    if n_elim == 0:
        return 0.0

    combined = weight * fan_vote + (1 - weight) * judge_share
    would_elim = set(np.argsort(combined)[:n_elim])

    fan_rank = ranks_from_scores(fan_vote)
    judge_rank = ranks_from_scores(judge_share)

    special = 0
    survivors = 0
    for i in range(n):
        if i not in would_elim:
            survivors += 1
            if abs(fan_rank[i] - judge_rank[i]) >= epsilon:
                special += 1

    return special / survivors if survivors > 0 else 0.0


def count_special_stars(
    vote_df: pd.DataFrame,
    weight: float,
    epsilon: int = 3,
) -> int:
    """Count total special stars across all weeks for a given weight."""
    total = 0
    for (season, week), group in vote_df.groupby(["season", "week"]):
        n = len(group)
        if n < 3:
            continue
        n_elim = int(group["eliminated"].sum())
        if n_elim == 0:
            continue

        fan_vote = group["fan_vote"].values
        judge_share = group["judge_share"].values
        combined = weight * fan_vote + (1 - weight) * judge_share
        would_elim = set(np.argsort(combined)[:n_elim])

        fan_rank = ranks_from_scores(fan_vote)
        judge_rank = ranks_from_scores(judge_share)

        for i in range(n):
            if i not in would_elim and abs(fan_rank[i] - judge_rank[i]) >= epsilon:
                total += 1

    return total


def find_w_exciting(
    vote_df: pd.DataFrame,
    epsilon: int = 3,
    num_points: int = 101,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Find the fan-vote weight that maximizes special stars.

    This weight represents the "most exciting" scenario where fan votes
    have maximum impact on which contestants survive.

    Returns
    -------
    w_exciting : float
        The optimal exciting weight.
    weights : np.ndarray
        All weight values tested.
    counts : np.ndarray
        Special star count for each weight.
    """
    weights = np.linspace(0, 1, num_points)
    counts = np.array([count_special_stars(vote_df, w, epsilon) for w in weights])
    best_w = float(weights[np.argmax(counts)])
    return best_w, weights, counts


def run_all_seasons(
    system: DynamicWeightSystem,
    vote_df: pd.DataFrame,
) -> pd.DataFrame:
    """Simulate the dynamic weight across all seasons and weeks.

    Returns
    -------
    pd.DataFrame
        Columns: season, week, special_ratio, omega_sched, penalty, omega, omega_target
    """
    records = []
    for season in vote_df["season"].unique():
        season_df = vote_df[vote_df["season"] == season]
        current_omega = system.w_exciting

        for week in sorted(season_df["week"].unique()):
            week_df = season_df[season_df["week"] == week]
            special_ratio = compute_special_ratio(week_df, current_omega, system.epsilon)

            omega_sched = system.omega_scheduled(week)
            penalty = system.penalty(special_ratio)
            omega_target = max(0.0, omega_sched - penalty)

            records.append({
                "season": season,
                "week": week,
                "special_ratio": special_ratio,
                "omega_sched": omega_sched,
                "penalty": penalty,
                "omega": current_omega,
                "omega_target": omega_target,
            })

            current_omega = omega_target

    return pd.DataFrame(records)
