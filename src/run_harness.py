"""Run the Phase-3 harness on the full weekly panel for each fuel target.

Usage:  .venv312/Scripts/python.exe src/run_harness.py [gasoline|diesel|kerosene|all]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import direction_label  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "weekly_panel.csv"
OUT = ROOT / "data" / "processed" / "harness_results.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import run_experiment  # noqa: E402

CLASSES = ["hike", "rollback", "flat"]


def logit_factory(Xtr, ytr, Xte, feat_cols):
    """3-class direction model; predicted magnitude = train mean of that class."""
    ycls = np.array([direction_label(v) for v in ytr])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    model.fit(Xtr[feat_cols], ycls)
    pred_cls = model.predict(Xte[feat_cols])
    means = {c: float(ytr[ycls == c].mean()) if np.any(ycls == c) else 0.0 for c in CLASSES}
    return np.array([means[c] for c in pred_cls]), None


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    targets = [f"y_{f}" for f in ("gasoline", "diesel", "kerosene")] if which == "all" else [f"y_{which}"]
    panel = pd.read_csv(PANEL, parse_dates=["effective_date"])
    all_res = {}
    for target in targets:
        print(f"\n{'='*70}\nTARGET {target}  ({len(panel)} weeks)\n{'='*70}")
        res = run_experiment(panel, target=target, model_factory=logit_factory,
                             min_train=52, holdout_weeks=26)
        print(f"walk-forward folds: {res.n_folds}")
        hdr = f"{'model':<14}{'MAE':>8}{'RMSE':>8}{'MAPE':>8}{'dirAcc':>8}{'F1':>8}"
        print(hdr)
        for name, m in sorted(res.models.items(), key=lambda kv: -kv[1].get("dir_acc", 0)):
            print(f"{name:<14}{m['mae']:>8.3f}{m['rmse']:>8.3f}{m['mape']:>8.3f}"
                  f"{m['dir_acc']:>8.3f}{m['dir_f1']:>8.3f}")
        if res.dm_vs_baselines:
            print("\nDiebold-Mariano (model vs baseline): stat, p")
            for b, (stat, p) in res.dm_vs_baselines.get("model", {}).items():
                print(f"  vs {b:<14} {stat:>7.2f}  p={p:.4f}")
        print("leakage:", json.dumps(res.leakage, default=str)[:400])
        all_res[target] = {
            "models": res.models,
            "dm": {k: {b: list(v) for b, v in d.items()} for k, d in res.dm_vs_baselines.items()},
            "leakage": res.leakage,
            "n_folds": res.n_folds,
        }
    OUT.write_text(json.dumps(all_res, indent=2, default=str))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
