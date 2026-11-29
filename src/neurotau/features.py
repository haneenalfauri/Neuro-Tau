"""Turn the longitudinal table into (current scan -> next scan) training pairs.

For every subject with scans ``s_1 < s_2 < ... < s_k`` we build the pairs
``(s_i, s_{i+1})``. Inputs describe visit ``i`` plus the time until the next
visit; the target is the regional tau SUVR at visit ``i + 1``.

Models are trained to predict the *change* in SUVR. Adding the change back to
the current value gives the predicted SUVR, which is what gets evaluated.
Predicting zero change is the persistence baseline every model has to beat.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import DIAGNOSES, amyloid_columns, tau_columns

FEATURE_SETS = {
    "tau": ("tau",),
    "tau_amy": ("tau", "amyloid"),
    "tau_amy_demo": ("tau", "amyloid", "demographics"),
}


@dataclass
class PairData:
    X: np.ndarray                # (n_pairs, n_features)
    y_current: np.ndarray        # (n_pairs, n_regions) tau at visit i
    y_next: np.ndarray           # (n_pairs, n_regions) tau at visit i+1
    rid: np.ndarray              # subject id per pair
    dx: np.ndarray               # baseline diagnosis per pair (for stratifying)
    meta: pd.DataFrame           # age, sex, APOE4, interval, per pair
    feature_names: list[str]
    target_names: list[str]
    weights: np.ndarray = field(default=None)

    @property
    def y_delta(self) -> np.ndarray:
        return self.y_next - self.y_current

    def subset(self, idx: np.ndarray) -> "PairData":
        return PairData(
            X=self.X[idx],
            y_current=self.y_current[idx],
            y_next=self.y_next[idx],
            rid=self.rid[idx],
            dx=self.dx[idx],
            meta=self.meta.iloc[idx].reset_index(drop=True),
            feature_names=self.feature_names,
            target_names=self.target_names,
            weights=self.weights[idx],
        )

    def __len__(self) -> int:
        return len(self.rid)


def build_pairs(df: pd.DataFrame, feature_set: str = "tau_amy_demo") -> PairData:
    """Build consecutive-visit pairs with the inputs for ``feature_set``."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {list(FEATURE_SETS)}")
    groups = FEATURE_SETS[feature_set]

    tau_cols = tau_columns(df)
    amy_cols = amyloid_columns(df)
    df = df.sort_values(["RID", "SCANDATE"])

    nxt = df.groupby("RID").shift(-1)
    has_next = nxt["SCANDATE"].notna()
    cur = df[has_next].reset_index(drop=True)
    nxt = nxt[has_next].reset_index(drop=True)

    interval_years = (nxt["SCANDATE"] - cur["SCANDATE"]).dt.days.to_numpy() / 365.25

    blocks = [interval_years[:, None]]
    names = ["interval_years"]
    if "tau" in groups:
        blocks.append(cur[tau_cols].to_numpy())
        names += tau_cols
    if "amyloid" in groups:
        blocks.append(cur[amy_cols].to_numpy())
        names += amy_cols
    if "demographics" in groups:
        dx_onehot = np.stack([(cur["DX_bl"] == d).to_numpy() for d in DIAGNOSES], axis=1)
        blocks += [
            cur[["AGE", "SEX_MALE", "APOE4"]].to_numpy(),
            dx_onehot,
        ]
        names += ["age", "sex_male", "apoe4"] + [f"dx_{d}" for d in DIAGNOSES]

    X = np.hstack(blocks).astype(np.float32)

    # Subjects with more visits contribute more pairs; weight each pair by
    # 1 / (pairs for that subject) so every subject counts equally.
    rid = cur["RID"].to_numpy()
    pairs_per_subject = pd.Series(rid).map(pd.Series(rid).value_counts()).to_numpy()

    meta = pd.DataFrame(
        {
            "RID": rid,
            "age": cur["AGE"].to_numpy(),
            "sex_male": cur["SEX_MALE"].to_numpy(),
            "apoe4": cur["APOE4"].to_numpy(),
            "dx": cur["DX_bl"].to_numpy(),
            "interval_years": interval_years,
        }
    )

    return PairData(
        X=X,
        y_current=cur[tau_cols].to_numpy(dtype=np.float32),
        y_next=nxt[tau_cols].to_numpy(dtype=np.float32),
        rid=rid,
        dx=cur["DX_bl"].to_numpy(),
        meta=meta,
        feature_names=names,
        target_names=tau_cols,
        weights=(1.0 / pairs_per_subject).astype(np.float32),
    )
