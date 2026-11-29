"""Subject-level nested cross-validation.

* Folds are split by subject (RID): all pairs from one person land in the
  same fold, so the model is always tested on people it has never seen.
* Folds are stratified by baseline diagnosis so each fold has a similar mix
  of CN / SMC / EMCI / LMCI / AD.
* Inputs and targets are standardised with statistics from the training
  part of each split only.
* Hyperparameters are chosen in the inner loop by mean inner-fold MAE, then
  the chosen configuration is refit on the full outer-training set and
  scored once on the outer test fold.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .features import PairData

Factory = Callable[[dict[str, Any], int, int], Any]


def subject_folds(data: PairData, n_splits: int, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(data.X, data.dx, groups=data.rid))
    for train_idx, test_idx in folds:
        overlap = set(data.rid[train_idx]) & set(data.rid[test_idx])
        assert not overlap, f"subjects in both train and test: {sorted(overlap)[:5]}"
    return folds


def param_grid(grid: dict[str, list]) -> Iterator[dict[str, Any]]:
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, values))


def fit_predict(factory: Factory, params: dict, train: PairData, test: PairData) -> np.ndarray:
    """Fit on ``train`` and return predicted next-visit SUVR for ``test``."""
    x_scaler = StandardScaler().fit(train.X)
    y_scaler = StandardScaler().fit(train.y_delta)

    model = factory(params, train.X.shape[1], train.y_delta.shape[1])
    model.fit(
        x_scaler.transform(train.X),
        y_scaler.transform(train.y_delta),
        sample_weight=train.weights,
    )
    delta_hat = y_scaler.inverse_transform(model.predict(x_scaler.transform(test.X)))
    return test.y_current + delta_hat


def weighted_mae(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    per_pair = np.abs(y_true - y_pred).mean(axis=1)
    return float(np.average(per_pair, weights=weights))


@dataclass
class FoldResult:
    fold: int
    best_params: dict[str, Any]
    inner_scores: list[tuple[dict[str, Any], float]]
    test_idx: np.ndarray
    y_pred: np.ndarray


@dataclass
class NestedCVResult:
    folds: list[FoldResult] = field(default_factory=list)

    def predictions(self, n: int, n_regions: int) -> np.ndarray:
        """Out-of-fold predictions aligned with the original pair order."""
        out = np.full((n, n_regions), np.nan, dtype=np.float32)
        for f in self.folds:
            out[f.test_idx] = f.y_pred
        return out


def nested_cv(
    data: PairData,
    factory: Factory,
    grid: dict[str, list],
    outer_splits: int = 5,
    inner_splits: int = 5,
    seed: int = 0,
    verbose: bool = True,
) -> NestedCVResult:
    result = NestedCVResult()
    configs = list(param_grid(grid))

    for k, (train_idx, test_idx) in enumerate(subject_folds(data, outer_splits, seed), start=1):
        outer_train, outer_test = data.subset(train_idx), data.subset(test_idx)

        inner_folds = subject_folds(outer_train, inner_splits, seed + k)
        scores = []
        for params in configs:
            fold_maes = []
            for itr, ival in inner_folds:
                tr, va = outer_train.subset(itr), outer_train.subset(ival)
                pred = fit_predict(factory, params, tr, va)
                fold_maes.append(weighted_mae(va.y_next, pred, va.weights))
            scores.append((params, float(np.mean(fold_maes))))

        best_params, best_score = min(scores, key=lambda s: s[1])
        y_pred = fit_predict(factory, best_params, outer_train, outer_test)
        test_mae = weighted_mae(outer_test.y_next, y_pred, outer_test.weights)

        if verbose:
            print(
                f"outer fold {k}: inner MAE {best_score:.4f}, "
                f"test MAE {test_mae:.4f}, params {best_params}"
            )
        result.folds.append(FoldResult(k, best_params, scores, test_idx, y_pred))

    return result
