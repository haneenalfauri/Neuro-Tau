"""Metrics and summaries for out-of-fold predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .features import PairData
from .regions import ggseg_label

AGE_BINS = [0, 60, 70, 80, 120]
AGE_LABELS = ["<60", "60-69", "70-79", "80+"]


def subject_errors(data: PairData, y_pred: np.ndarray) -> pd.Series:
    """Mean absolute error per subject (averaged over regions and visits)."""
    per_pair = np.abs(data.y_next - y_pred).mean(axis=1)
    return pd.Series(per_pair).groupby(data.rid).mean()


def summary(data: PairData, y_pred: np.ndarray, label: str = "model") -> pd.DataFrame:
    """Overall MAE / RMSE for the model and the no-change baseline.

    Errors are computed per subject first so people with more scans do not
    dominate, and the model is compared with the baseline using a paired
    Wilcoxon signed-rank test on those per-subject errors.
    """
    baseline = data.y_current
    model_err = subject_errors(data, y_pred)
    base_err = subject_errors(data, baseline)
    p = wilcoxon(model_err, base_err).pvalue if len(model_err) > 1 else np.nan

    def rmse(pred):
        return float(np.sqrt(np.mean((data.y_next - pred) ** 2)))

    return pd.DataFrame(
        {
            "MAE (subject mean)": [model_err.mean(), base_err.mean()],
            "RMSE": [rmse(y_pred), rmse(baseline)],
        },
        index=[label, "no-change baseline"],
    ).assign(**{"Wilcoxon p (vs baseline)": [p, np.nan]})


def region_mae(data: PairData, y_pred: np.ndarray) -> pd.DataFrame:
    """MAE per region for the model and the baseline, indexed by ggseg label."""
    model = np.abs(data.y_next - y_pred).mean(axis=0)
    base = np.abs(data.y_next - data.y_current).mean(axis=0)
    labels = [ggseg_label(c) for c in data.target_names]
    df = pd.DataFrame({"model": model, "baseline": base}, index=labels)
    df["improvement_%"] = 100 * (df["baseline"] - df["model"]) / df["baseline"]
    return df.sort_values("improvement_%", ascending=False)


def subgroup_mae(data: PairData, y_pred: np.ndarray) -> dict[str, pd.DataFrame]:
    """MAE by age group, sex and APOE4 copies, for model and baseline."""
    meta = data.meta.copy()
    meta["model"] = np.abs(data.y_next - y_pred).mean(axis=1)
    meta["baseline"] = np.abs(data.y_next - data.y_current).mean(axis=1)
    meta["age_group"] = pd.cut(meta["age"], AGE_BINS, labels=AGE_LABELS, right=False)
    meta["sex"] = meta["sex_male"].map({1: "Male", 0: "Female"})

    out = {}
    for col in ("age_group", "sex", "apoe4", "dx"):
        g = meta.groupby(col, observed=True)
        out[col] = pd.DataFrame(
            {
                "n_pairs": g.size(),
                "n_subjects": g["RID"].nunique(),
                "model_MAE": g["model"].mean(),
                "baseline_MAE": g["baseline"].mean(),
            }
        )
    return out
