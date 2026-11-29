"""Run the nested cross-validation and ablation study.

Real data:
    python scripts/run_nested_cv.py \
        --tau data/UCBERKELEY_TAUPVC_6MM_14Feb2024.csv \
        --amyloid data/UCBERKELEY_AMY_6MM_17Feb2024.csv \
        --adnimerge data/ADNIMERGE_17Feb2024.csv

Pipeline check without ADNI access:
    python scripts/run_nested_cv.py --synthetic --backend sklearn --quick
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neurotau import evaluation, plotting  # noqa: E402
from neurotau.cv import nested_cv  # noqa: E402
from neurotau.data import build_dataset, load_dataset  # noqa: E402
from neurotau.features import FEATURE_SETS, build_pairs  # noqa: E402
from neurotau.model import FACTORIES  # noqa: E402
from neurotau.synthetic import make_synthetic_adni  # noqa: E402

FULL_GRID = {
    "activation": ["relu", "elu", "leaky_relu", "swish"],
    "learning_rate": [1e-3, 1e-2],
    "hidden_layers": [2, 3, 4],
    "units": [16, 32, 64, 128],
    "epochs": [600],
}
QUICK_GRID = {
    "activation": ["relu"],
    "learning_rate": [1e-3],
    "hidden_layers": [1, 2],
    "units": [32],
    "epochs": [300],
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tau")
    p.add_argument("--amyloid")
    p.add_argument("--adnimerge")
    p.add_argument("--synthetic", action="store_true", help="use generated data with the ADNI layout")
    p.add_argument("--backend", choices=list(FACTORIES), default="keras")
    p.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS), choices=list(FEATURE_SETS))
    p.add_argument("--outer", type=int, default=5)
    p.add_argument("--inner", type=int, default=5)
    p.add_argument("--quick", action="store_true", help="tiny grid and 3x3 folds")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        df, report = build_dataset(*make_synthetic_adni(seed=args.seed))
    else:
        if not all([args.tau, args.amyloid, args.adnimerge]):
            raise SystemExit("Pass --tau, --amyloid and --adnimerge, or use --synthetic.")
        df, report = load_dataset(args.tau, args.amyloid, args.adnimerge)
    print(report, end="\n\n")

    grid = QUICK_GRID if args.quick else FULL_GRID
    outer, inner = (3, 3) if args.quick else (args.outer, args.inner)
    factory = FACTORIES[args.backend]

    ablation = []
    for fs in args.feature_sets:
        print(f"== feature set: {fs}")
        data = build_pairs(df, fs)
        res = nested_cv(data, factory, grid, outer, inner, seed=args.seed)
        y_pred = res.predictions(len(data), len(data.target_names))

        summ = evaluation.summary(data, y_pred, label=fs)
        print(summ.round(4).to_string(), end="\n\n")
        ablation.append(
            {
                "feature_set": fs,
                "model_MAE": summ.iloc[0, 0],
                "baseline_MAE": summ.iloc[1, 0],
                "wilcoxon_p": summ.iloc[0, 2],
                "best_params": [f.best_params for f in res.folds],
            }
        )

        regions = evaluation.region_mae(data, y_pred)
        regions.to_csv(out / f"region_mae_{fs}.csv")
        groups = evaluation.subgroup_mae(data, y_pred)
        pd.concat(groups, names=["grouping", "level"]).to_csv(out / f"subgroup_mae_{fs}.csv")

        plotting.plot_region_mae(regions)
        plt.savefig(out / f"region_mae_{fs}.png", dpi=150, bbox_inches="tight")
        plotting.plot_subgroups(groups)
        plt.savefig(out / f"subgroups_{fs}.png", dpi=150, bbox_inches="tight")
        plt.close("all")

    table = pd.DataFrame(ablation).set_index("feature_set")
    table.drop(columns="best_params").to_csv(out / "ablation.csv")
    with open(out / "best_params.json", "w") as f:
        json.dump({r["feature_set"]: r["best_params"] for r in ablation}, f, indent=2)
    plotting.plot_ablation(table)
    plt.savefig(out / "ablation.png", dpi=150, bbox_inches="tight")

    print(table.drop(columns="best_params").round(4).to_string())
    print(f"\nResults written to {out.resolve()}")


if __name__ == "__main__":
    main()
