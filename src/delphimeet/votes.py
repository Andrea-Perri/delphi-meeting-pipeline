"""Agreement statistics for one Delphi round, and stability between rounds.

Votes are a DataFrame with one row per panellist and one column per statement code,
holding Likert scores (default scale 1-5). Missing votes are NaN and are left out of
that statement's denominator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def agreement_table(
    votes: pd.DataFrame,
    threshold: float = 0.75,
    agree_min: int = 4,
    disagree_max: int = 2,
    iqr_max: float | None = None,
    scale: tuple[int, int] = (1, 5),
) -> pd.DataFrame:
    """One row per statement: n, agreement %, median, IQR, distribution and consensus flag.

    Consensus means the share of votes ``>= agree_min`` reaches ``threshold``; if
    ``iqr_max`` is given the interquartile range must also be ``<= iqr_max`` (a common
    second criterion, e.g. IQR <= 1 on a 5-point scale).
    """
    lo, hi = scale
    rows = []
    for code in votes.columns:
        v = pd.to_numeric(votes[code], errors="coerce").dropna()
        if ((v < lo) | (v > hi)).any():
            raise ValueError(f"{code}: votes outside the {lo}-{hi} scale")
        n = len(v)
        q1, med, q3 = np.percentile(v, [25, 50, 75]) if n else (np.nan,) * 3
        agree = int((v >= agree_min).sum())
        row = {
            "code": code,
            "n": n,
            "agree": agree,
            "agree_pct": agree / n if n else np.nan,
            "disagree_pct": (v <= disagree_max).mean() if n else np.nan,
            "median": med,
            "q1": q1,
            "q3": q3,
            "iqr": q3 - q1,
            "mean": v.mean() if n else np.nan,
            **{f"n_{k}": int((v == k).sum()) for k in range(lo, hi + 1)},
        }
        ok = n > 0 and row["agree_pct"] >= threshold - 1e-12
        if iqr_max is not None:
            ok = ok and row["iqr"] <= iqr_max
        row["consensus"] = bool(ok)
        rows.append(row)
    return pd.DataFrame(rows).set_index("code")


def round_stability(previous: pd.DataFrame, current: pd.DataFrame, max_change: float = 0.15):
    """Change in agreement between two rounds for the statements present in both.

    ``stable`` is True when agreement moved by no more than ``max_change`` (15 percentage
    points is a frequent stopping rule). Inputs are outputs of :func:`agreement_table`.
    """
    common = previous.index.intersection(current.index)
    out = pd.DataFrame(
        {
            "agree_pct_prev": previous.loc[common, "agree_pct"],
            "agree_pct_curr": current.loc[common, "agree_pct"],
            "iqr_prev": previous.loc[common, "iqr"],
            "iqr_curr": current.loc[common, "iqr"],
        }
    )
    out["change"] = out["agree_pct_curr"] - out["agree_pct_prev"]
    out["stable"] = out["change"].abs() <= max_change + 1e-12
    return out
