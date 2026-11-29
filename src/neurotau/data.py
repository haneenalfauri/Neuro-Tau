"""Load and merge the ADNI tables into one longitudinal dataset.

Inputs (downloaded from ADNI/LONI, not included in this repository):

* ``UCBERKELEY_TAUPVC_6MM_*.csv`` - partial-volume-corrected tau-PET SUVRs
* ``UCBERKELEY_AMY_6MM_*.csv``    - amyloid-PET SUVRs
* ``ADNIMERGE_*.csv``             - demographics, APOE4 and diagnosis

Output: one row per tau scan with regional tau SUVRs, the closest amyloid
scan (within a tolerance window), and subject-level covariates. Only subjects
with at least two usable tau scans are kept.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .regions import find_region_columns

DIAGNOSES = ("CN", "SMC", "EMCI", "LMCI", "AD")
AMY_SUFFIX = "_AMY"


@dataclass(frozen=True)
class MergeReport:
    """Subject and scan counts after each step, for the methods section."""

    tau_scans: int
    tau_subjects: int
    after_amyloid_match: int
    after_covariates: int
    final_scans: int
    final_subjects: int

    def __str__(self) -> str:
        return (
            f"tau scans: {self.tau_scans} ({self.tau_subjects} subjects)\n"
            f"with amyloid match: {self.after_amyloid_match} scans\n"
            f"with complete covariates: {self.after_covariates} scans\n"
            f"final (>=2 scans/subject): {self.final_scans} scans "
            f"({self.final_subjects} subjects)"
        )


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def _prepare_pet(df: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    regions = find_region_columns(df.columns)
    out = df[["RID", "SCANDATE", *regions]].copy()
    out["SCANDATE"] = pd.to_datetime(out["SCANDATE"])
    out = out.drop_duplicates(["RID", "SCANDATE"]).dropna()
    if suffix:
        out = out.rename(columns={c: c + suffix for c in regions})
    return out.sort_values(["RID", "SCANDATE"]).reset_index(drop=True)


def baseline_covariates(adnimerge: pd.DataFrame) -> pd.DataFrame:
    """One row per subject: baseline age/date, sex, APOE4 and diagnosis.

    In ADNIMERGE, ``AGE`` is the age at the baseline visit and is repeated on
    every visit row, so it has to be paired with the baseline exam date.
    """
    df = adnimerge.copy()
    df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"])
    if "EXAMDATE_bl" in df:
        df["EXAMDATE_bl"] = pd.to_datetime(df["EXAMDATE_bl"])
    else:
        df["EXAMDATE_bl"] = df.groupby("RID")["EXAMDATE"].transform("min")

    df = df.sort_values(["RID", "EXAMDATE"])
    cov = df.groupby("RID", as_index=False).agg(
        AGE_bl=("AGE", "first"),
        EXAMDATE_bl=("EXAMDATE_bl", "first"),
        PTGENDER=("PTGENDER", "first"),
        APOE4=("APOE4", "first"),
        DX_bl=("DX_bl", "first"),
    )
    cov["SEX_MALE"] = cov["PTGENDER"].map({"Male": 1, "Female": 0})
    return cov.drop(columns="PTGENDER")


def build_dataset(
    tau: pd.DataFrame,
    amyloid: pd.DataFrame,
    adnimerge: pd.DataFrame,
    amyloid_window_days: int = 365,
) -> tuple[pd.DataFrame, MergeReport]:
    """Merge tau, amyloid and covariates into a longitudinal table."""
    tau = _prepare_pet(tau)
    amy = _prepare_pet(amyloid, suffix=AMY_SUFFIX)
    amy = amy.rename(columns={"SCANDATE": "AMY_SCANDATE"})
    n_tau, n_subj = len(tau), tau["RID"].nunique()

    # Nearest amyloid scan within the window (either direction). Matching on
    # calendar year instead would accept scans 23 months apart and reject
    # scans a few weeks apart across New Year.
    merged = pd.merge_asof(
        tau.sort_values("SCANDATE"),
        amy.sort_values("AMY_SCANDATE"),
        left_on="SCANDATE",
        right_on="AMY_SCANDATE",
        by="RID",
        direction="nearest",
        tolerance=pd.Timedelta(days=amyloid_window_days),
    ).dropna()
    n_amy = len(merged)

    cov = baseline_covariates(adnimerge)
    merged = merged.merge(cov, on="RID", how="inner")
    years_since_bl = (merged["SCANDATE"] - merged["EXAMDATE_bl"]).dt.days / 365.25
    merged["AGE"] = merged["AGE_bl"] + years_since_bl
    merged = merged[merged["DX_bl"].isin(DIAGNOSES)]
    merged = merged.dropna(subset=["AGE", "SEX_MALE", "APOE4", "DX_bl"])
    n_cov = len(merged)

    scans_per_subject = merged.groupby("RID")["SCANDATE"].transform("count")
    merged = merged[scans_per_subject >= 2]
    merged = merged.drop(columns=["AGE_bl", "EXAMDATE_bl"])
    merged = merged.sort_values(["RID", "SCANDATE"]).reset_index(drop=True)

    report = MergeReport(
        tau_scans=n_tau,
        tau_subjects=n_subj,
        after_amyloid_match=n_amy,
        after_covariates=n_cov,
        final_scans=len(merged),
        final_subjects=merged["RID"].nunique(),
    )
    return merged, report


def load_dataset(
    tau_csv: str | Path,
    amyloid_csv: str | Path,
    adnimerge_csv: str | Path,
    amyloid_window_days: int = 365,
) -> tuple[pd.DataFrame, MergeReport]:
    return build_dataset(
        read_csv(tau_csv),
        read_csv(amyloid_csv),
        read_csv(adnimerge_csv),
        amyloid_window_days=amyloid_window_days,
    )


def tau_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.endswith("_SUVR")]


def amyloid_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.endswith("_SUVR" + AMY_SUFFIX)]
