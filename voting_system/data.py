"""Data loading and preprocessing for competition voting data."""

import re
from typing import Optional

import numpy as np
import pandas as pd


def parse_elimination_week(results: str) -> Optional[int]:
    """Extract elimination week from results text.

    Handles formats like:
        "Eliminated Week 3"
        "Withdrew Week 5"
        "Quit Week 4"
    """
    if not isinstance(results, str):
        return None
    match = re.search(
        r"(Eliminated|Withdrew|Withdrawn|Quit)\s+Week\s+(\d+)",
        results,
        flags=re.IGNORECASE,
    )
    return int(match.group(2)) if match else None


def detect_score_columns(df: pd.DataFrame) -> dict:
    """Detect judge score columns of the form week{N}_judge{M}_score.

    Returns
    -------
    dict[int, list[str]]
        Mapping from week number to sorted list of score column names.
    """
    pattern = re.compile(r"week(\d+)_judge(\d+)_score$", re.IGNORECASE)
    week_set: set[int] = set()
    score_cols: list[str] = []

    for col in df.columns:
        m = pattern.search(col)
        if m:
            week_set.add(int(m.group(1)))
            score_cols.append(col)

    week_to_cols: dict[int, list[str]] = {}
    for w in sorted(week_set):
        cols_w = [
            c for c in score_cols
            if re.search(rf"week{w}_judge\d+_score$", c, re.IGNORECASE)
        ]
        if cols_w:
            cols_w.sort(key=lambda x: int(
                re.search(r"judge(\d+)_score$", x, re.IGNORECASE).group(1)
            ))
            week_to_cols[w] = cols_w

    return week_to_cols


def load_competition_data(path: str) -> pd.DataFrame:
    """Load and preprocess the competition CSV into long-format data.

    Parameters
    ----------
    path : str
        Path to CSV with columns: season, celebrity_name, placement,
        results, and week{N}_judge{M}_score columns.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns:
        season, week, name, elim_week, J, judge_share, eliminated
    """
    df = pd.read_csv(path)
    week_to_cols = detect_score_columns(df)
    weeks = sorted(week_to_cols.keys())

    if not weeks:
        raise ValueError("No week*_judge*_score columns found in data.")

    df["elim_week"] = df["results"].apply(parse_elimination_week)

    rows = []
    for _, r in df.iterrows():
        season = int(r["season"])
        elim_week = r["elim_week"]
        name = r["celebrity_name"]

        for w in weeks:
            if elim_week is not None and w > elim_week:
                continue
            cols = week_to_cols.get(w)
            if not cols:
                continue
            scores = pd.to_numeric(r[cols], errors="coerce")
            J = float(np.nansum(scores.values))
            if J <= 0:
                continue
            rows.append({
                "season": season,
                "week": w,
                "name": name,
                "elim_week": elim_week,
                "J": J,
                "eliminated": (elim_week is not None and elim_week == w),
            })

    long_df = pd.DataFrame(rows)
    long_df["J_sum"] = long_df.groupby(["season", "week"])["J"].transform("sum")
    long_df["judge_share"] = long_df["J"] / long_df["J_sum"]

    return long_df


def preprocess(path: str) -> pd.DataFrame:
    """Alias for load_competition_data."""
    return load_competition_data(path)
