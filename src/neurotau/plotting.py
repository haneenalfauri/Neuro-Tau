"""Figures for the cohort description and model results."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DX_ORDER = ["CN", "SMC", "EMCI", "LMCI", "AD"]


def plot_cohort_age(df: pd.DataFrame, ax=None):
    """Baseline age by diagnosis and sex (one point per subject)."""
    ax = ax or plt.subplots(figsize=(7, 4))[1]
    first = df.sort_values("SCANDATE").drop_duplicates("RID")
    width = 0.38
    for offset, (sex, label) in zip((-width / 2, width / 2), ((0, "Female"), (1, "Male"))):
        data = [first.loc[(first["DX_bl"] == d) & (first["SEX_MALE"] == sex), "AGE"] for d in DX_ORDER]
        pos = np.arange(len(DX_ORDER)) + offset
        bp = ax.boxplot(data, positions=pos, widths=width * 0.9, patch_artist=True, showfliers=False)
        for box in bp["boxes"]:
            box.set_facecolor("#9db4d6" if sex == 0 else "#e2b48a")
        ax.plot([], [], "s", color="#9db4d6" if sex == 0 else "#e2b48a", label=label)
    ax.set_xticks(range(len(DX_ORDER)), DX_ORDER)
    ax.set_xlabel("Baseline diagnosis")
    ax.set_ylabel("Age at first tau scan (years)")
    ax.legend(frameon=False)
    return ax


def plot_region_mae(region_df: pd.DataFrame, top: int = 20, ax=None):
    """Model vs baseline MAE for the regions with the largest improvement."""
    df = region_df.head(top)[::-1]
    ax = ax or plt.subplots(figsize=(7, 0.3 * len(df) + 1))[1]
    y = np.arange(len(df))
    ax.barh(y + 0.2, df["baseline"], height=0.4, color="#bbbbbb", label="No-change baseline")
    ax.barh(y - 0.2, df["model"], height=0.4, color="#3a6ea5", label="MLP")
    ax.set_yticks(y, df.index)
    ax.set_xlabel("MAE (SUVR)")
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    return ax


def plot_subgroups(groups: dict[str, pd.DataFrame], axes=None):
    """MAE by age group, sex and APOE4 for model and baseline."""
    keys = ["age_group", "sex", "apoe4"]
    titles = {"age_group": "Age group", "sex": "Sex", "apoe4": "APOE4 copies"}
    if axes is None:
        _, axes = plt.subplots(1, len(keys), figsize=(12, 3.5), sharey=True)
    for ax, key in zip(axes, keys):
        g = groups[key]
        x = np.arange(len(g))
        ax.bar(x - 0.2, g["baseline_MAE"], 0.4, color="#bbbbbb", label="No-change baseline")
        ax.bar(x + 0.2, g["model_MAE"], 0.4, color="#3a6ea5", label="MLP")
        ax.set_xticks(x, [f"{i}\n(n={n})" for i, n in zip(g.index, g["n_subjects"])])
        ax.set_title(titles[key])
    axes[0].set_ylabel("MAE (SUVR)")
    axes[0].legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.1))
    plt.tight_layout()
    return axes


def plot_ablation(table: pd.DataFrame, ax=None):
    """Bar chart of subject-level MAE per feature set (with baseline line)."""
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    ax.bar(table.index, table["model_MAE"], color="#3a6ea5")
    ax.axhline(table["baseline_MAE"].iloc[0], color="#888888", ls="--", label="No-change baseline")
    ax.set_ylabel("MAE (SUVR)")
    ax.legend(frameon=False)
    return ax


def plot_brain_maps(region_df: pd.DataFrame, column: str = "model", title: str = ""):
    """Cortical and subcortical maps of a per-region value (requires ggseg)."""
    import ggseg

    values = region_df[column].to_dict()
    vmin, vmax = float(region_df[column].min()), float(region_df[column].max())
    ggseg.plot_dk(values, cmap="hot", background="w", edgecolor="k",
                  title=title, ylabel="MAE", vminmax=[vmin, vmax])
    ggseg.plot_aseg(values, cmap="hot", background="k", edgecolor="w",
                    bordercolor="gray", title=title, ylabel="MAE", vminmax=[vmin, vmax])
