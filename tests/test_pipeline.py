import numpy as np
import pandas as pd
import pytest

from neurotau.cv import fit_predict, nested_cv, subject_folds
from neurotau.data import baseline_covariates, build_dataset, tau_columns
from neurotau.evaluation import region_mae, subgroup_mae, summary
from neurotau.features import build_pairs
from neurotau.model import MeanChange, sklearn_mlp
from neurotau.regions import N_REGIONS, find_region_columns, ggseg_label
from neurotau.synthetic import make_synthetic_adni


@pytest.fixture(scope="module")
def dataset():
    df, report = build_dataset(*make_synthetic_adni(n_subjects=120, seed=1))
    return df, report


def test_region_columns_and_labels():
    tau, _, _ = make_synthetic_adni(n_subjects=3)
    cols = find_region_columns(tau.columns)
    assert len(cols) == N_REGIONS == 80
    assert ggseg_label("CTX_LH_ENTORHINAL_SUVR") == "entorhinal_left"
    assert ggseg_label("RIGHT_THALAMUS_PROPER_SUVR") == "Right-Thalamus"
    assert ggseg_label("LEFT_HIPPOCAMPUS_SUVR_AMY") == "Left-Hippocampus"


def test_missing_region_raises():
    tau, _, _ = make_synthetic_adni(n_subjects=3)
    with pytest.raises(KeyError):
        find_region_columns(tau.drop(columns="CTX_LH_INSULA_SUVR").columns)


def test_age_uses_baseline_date():
    merge = pd.DataFrame({
        "RID": [1, 1],
        "EXAMDATE": ["2018-01-01", "2020-01-01"],
        "AGE": [70.0, 70.0],  # ADNIMERGE repeats baseline age on every visit
        "PTGENDER": ["Male", "Male"],
        "APOE4": [1, 1],
        "DX_bl": ["CN", "CN"],
    })
    cov = baseline_covariates(merge)
    assert cov.loc[0, "EXAMDATE_bl"] == pd.Timestamp("2018-01-01")
    assert cov.loc[0, "AGE_bl"] == 70.0


def test_amyloid_matched_within_window():
    tau, amy, merge = make_synthetic_adni(n_subjects=30, seed=2)
    # Move one subject's amyloid scans far away: that subject must drop out.
    amy.loc[amy["RID"] == 1, "SCANDATE"] = "2005-01-01"
    df, _ = build_dataset(tau, amy, merge, amyloid_window_days=365)
    assert 1 not in set(df["RID"])
    gap = (df["SCANDATE"] - df["AMY_SCANDATE"]).abs().dt.days
    assert gap.max() <= 365


def test_dataset_is_longitudinal(dataset):
    df, report = dataset
    assert df.groupby("RID").size().min() >= 2
    assert not df[tau_columns(df)].isna().any().any()
    assert report.final_subjects == df["RID"].nunique()


def test_pairs_are_consecutive_visits(dataset):
    df, _ = dataset
    data = build_pairs(df, "tau_amy_demo")
    n_expected = int((df.groupby("RID").size() - 1).sum())
    assert len(data) == n_expected
    assert data.X.shape[1] == 1 + 80 + 80 + 3 + 5
    assert np.all(data.meta["interval_years"] > 0)
    # each subject's weights sum to one
    np.testing.assert_allclose(pd.Series(data.weights).groupby(data.rid).sum(), 1.0, rtol=1e-5)


def test_feature_sets_differ(dataset):
    df, _ = dataset
    widths = {fs: build_pairs(df, fs).X.shape[1] for fs in ("tau", "tau_amy", "tau_amy_demo")}
    assert widths == {"tau": 81, "tau_amy": 161, "tau_amy_demo": 169}


def test_folds_keep_subjects_together(dataset):
    df, _ = dataset
    data = build_pairs(df, "tau")
    folds = subject_folds(data, n_splits=5, seed=0)
    test_rids = [set(data.rid[te]) for _, te in folds]
    assert set().union(*test_rids) == set(data.rid)
    assert sum(len(s) for s in test_rids) == len(set(data.rid))


def test_mean_change_baseline(dataset):
    df, _ = dataset
    data = build_pairs(df, "tau")
    tr, te = subject_folds(data, 3)[0]
    train, test = data.subset(tr), data.subset(te)
    pred = fit_predict(lambda p, i, o: MeanChange(i, o), {}, train, test)
    expected = test.y_current + train.y_delta.mean(axis=0)
    np.testing.assert_allclose(pred, expected, atol=1e-4)


def test_nested_cv_end_to_end(dataset):
    df, _ = dataset
    data = build_pairs(df, "tau_amy_demo")
    grid = {"hidden_layers": [1], "units": [16, 32], "epochs": [200]}
    res = nested_cv(data, sklearn_mlp, grid, outer_splits=3, inner_splits=2, verbose=False)
    y_pred = res.predictions(len(data), 80)
    assert not np.isnan(y_pred).any()

    s = summary(data, y_pred)
    assert s.shape[0] == 2
    assert len(region_mae(data, y_pred)) == 80
    assert set(subgroup_mae(data, y_pred)) == {"age_group", "sex", "apoe4", "dx"}
