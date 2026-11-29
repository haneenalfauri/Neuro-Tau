"""Synthetic tables with the same layout as the ADNI files.

ADNI data cannot be redistributed, so this module generates fake data with
matching column names. It is only meant for running the pipeline end to end
and for tests; numbers produced on it say nothing about real tau biology.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DIAGNOSES
from .regions import CORTICAL_REGIONS, SUBCORTICAL_REGIONS


def _region_names() -> list[str]:
    cols = [f"CTX_{h}_{r}_SUVR" for h in ("LH", "RH") for r in CORTICAL_REGIONS]
    for side in ("LEFT", "RIGHT"):
        for r in SUBCORTICAL_REGIONS:
            suffix = "_PROPER" if r == "THALAMUS" else ""
            cols.append(f"{side}_{r}{suffix}_SUVR")
    return cols


def make_synthetic_adni(n_subjects: int = 200, seed: int = 0):
    """Return ``(tau, amyloid, adnimerge)`` DataFrames."""
    rng = np.random.default_rng(seed)
    regions = _region_names()
    n_reg = len(regions)

    # Regions differ in how early and how fast tau accumulates (Braak-like).
    vulnerability = rng.uniform(0.2, 1.0, n_reg)
    vulnerability[[regions.index("CTX_LH_ENTORHINAL_SUVR"),
                   regions.index("CTX_RH_ENTORHINAL_SUVR")]] = 1.3

    dx_stage = dict(zip(DIAGNOSES, (0.0, 0.1, 0.3, 0.6, 1.0)))
    tau_rows, amy_rows, merge_rows = [], [], []

    for rid in range(1, n_subjects + 1):
        dx = rng.choice(DIAGNOSES, p=[0.3, 0.3, 0.15, 0.15, 0.1])
        sex = rng.choice(["Female", "Male"])
        apoe4 = rng.choice([0, 1, 2], p=[0.55, 0.37, 0.08])
        age_bl = float(np.clip(rng.normal(73, 7), 55, 92))
        bl_date = pd.Timestamp("2016-01-01") + pd.Timedelta(days=int(rng.integers(0, 1500)))

        burden = dx_stage[dx] + 0.15 * apoe4 + rng.normal(0, 0.1)
        rate = 0.01 + 0.03 * max(burden, 0)
        subject_offset = rng.normal(0, 0.04, n_reg)

        merge_rows.append(dict(RID=rid, VISCODE="bl", EXAMDATE=bl_date, EXAMDATE_bl=bl_date,
                               AGE=round(age_bl, 1), PTGENDER=sex, APOE4=apoe4, DX_bl=dx))

        n_scans = rng.choice([2, 3, 4], p=[0.55, 0.3, 0.15])
        date = bl_date + pd.Timedelta(days=int(rng.integers(0, 365)))
        t = 0.0
        for _ in range(n_scans):
            tau = (1.05 + vulnerability * (0.6 * burden + rate * t)
                   + subject_offset + rng.normal(0, 0.03, n_reg))
            amy = 1.0 + 0.5 * max(burden, 0) + 0.02 * t + rng.normal(0, 0.04, n_reg)
            tau_rows.append({"RID": rid, "SCANDATE": date, **dict(zip(regions, tau))})
            amy_date = date + pd.Timedelta(days=int(rng.integers(-200, 200)))
            amy_rows.append({"RID": rid, "SCANDATE": amy_date, **dict(zip(regions, amy))})

            gap_days = int(rng.integers(300, 900))
            date += pd.Timedelta(days=gap_days)
            t += gap_days / 365.25

    tau = pd.DataFrame(tau_rows)
    amy = pd.DataFrame(amy_rows)
    for df in (tau, amy):
        df["SCANDATE"] = df["SCANDATE"].dt.strftime("%Y-%m-%d")
        df.insert(2, "VISCODE", "")
    adnimerge = pd.DataFrame(merge_rows)
    return tau, amy, adnimerge
