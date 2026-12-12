"""Run the Phase-3 harness on the full weekly panel for each fuel target.

Evaluates the PRODUCTION model (predict.train_direction_model: multinomial
logit + recency weighting + per-fuel GasWatch-scoped features +
probability-weighted class-mean magnitudes) against dumb baselines via
expanding-window walk-forward, Diebold-Mariano tests, and leakage checks.

Usage:  .venv312/Scripts/python.exe src/run_harness.py [gasoline|diesel|kerosene|all]

Variants per fuel:
  prod-hl52   production recipe with fixed 52-week recency half-life
  prod-auto   production recipe with per-fold half-life tuning on the
              fold's own training tail (cheaper approximation of
              predict.tune_half_life: last ~26 weeks, origins every 6)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from features import direction_label  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "weekly_panel.csv"
OUT = ROOT / "data" / "processed" / "harness_results.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import CLASSES, run_experiment  # noqa: E402
from predict import (HALF_LIFE_CANDIDATES, TARGETS, _feature_cols,  # noqa: E402
                     train_direction_model)


def _tune_hl_fast(train: pd.DataFrame, target: str,
                  window: int = 26) -> float:
    """Reduced-cost version of predict.tune_half_life for per-fold use:
    validates on the last `window` weeks of THIS fold's training data,
    origins every 6 weeks. Still strictly walk-forward safe."""
    feat = _feature_cols(train, target)
    n = len(train)
    val_start = max(60, n - window)
    origins = list(range(val_start, n, 6))
    if len(origins) < 3:
        return 52.0
    best_hl, best_acc = 52.0, -1.0
    for hl in HALF_LIFE_CANDIDATES:
        correct = total = 0
        for i in origins:
            tr, te = train.iloc[:i], train.iloc[i:i + 1]
            if pd.isna(te[target].iloc[0]):
                continue
            try:
                pipe, fcols, *_ = train_direction_model(tr, target, half_life=hl)
                Xte = te[fcols].apply(pd.to_numeric, errors="coerce")
                if Xte.isna().any(axis=1).iloc[0]:
                    continue
                if pipe.predict(Xte)[0] == direction_label(te[target].iloc[0]):
                    correct += 1
                total += 1
            except Exception:
                continue
        acc = correct / total if total else 0.0
        if acc > best_acc or (acc == best_acc and hl > best_hl):
            best_hl, best_acc = hl, acc
    return best_hl


def prod_factory(target: str, half_life=52.0):
    """Factory evaluating the exact production recipe.

    half_life: float weeks, or "auto" to tune per fold on the fold's
    training tail. Returns (expected_delta, proba[CLASSES order]).
    """
    def factory(Xtr, ytr, Xte, feat_cols, train, test):
        hl = _tune_hl_fast(train, target) if half_life == "auto" else half_life
        pipe, feat, means, coef, class_order, scaler = train_direction_model(
            train, target, half_life=hl)
        classes = list(pipe.named_steps["logisticregression"].classes_)
        Xte_f = Xte[feat]
        proba_raw = pipe.predict_proba(Xte_f)[0]
        proba = np.array([proba_raw[classes.index(c)] if c in classes else 0.0
                          for c in CLASSES])
        expected = float(sum(proba[i] * means.get(c, 0.0)
                             for i, c in enumerate(CLASSES)))
        return np.array([expected]), proba
    return factory


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    fuels = ["gasoline", "diesel", "kerosene"] if which == "all" else [which]
    panel = pd.read_csv(PANEL, parse_dates=["effective_date"])
    all_res = {}
    for fuel in fuels:
        target = TARGETS[fuel]
        print(f"\n{'='*70}\nTARGET {target}  ({len(panel)} weeks)\n{'='*70}")
        for variant, hl in [("prod-hl52", 52.0), ("prod-auto", "auto")]:
            print(f"\n--- {variant} ---")
            res = run_experiment(panel, target=target,
                                 model_factory=prod_factory(target, hl),
                                 min_train=52, holdout_weeks=26)
            print(f"walk-forward folds: {res.n_folds}")
            hdr = (f"{'model':<14}{'MAE':>8}{'RMSE':>8}{'MAPE':>8}"
                   f"{'dirAcc':>8}{'argmx':>8}{'F1':>8}{'Brier':>8}")
            print(hdr)
            for name, m in sorted(res.models.items(),
                                  key=lambda kv: -kv[1].get("dir_acc", 0)):
                print(f"{name:<14}{m['mae']:>8.3f}{m['rmse']:>8.3f}{m['mape']:>8.3f}"
                      f"{m['dir_acc']:>8.3f}{m.get('dir_acc_argmax', float('nan')):>8.3f}"
                      f"{m['dir_f1']:>8.3f}{m.get('brier', float('nan')):>8.3f}")
            if res.dm_vs_baselines:
                print("\nDiebold-Mariano (model vs baseline): stat, p")
                for b, (stat, p) in res.dm_vs_baselines.get("model", {}).items():
                    print(f"  vs {b:<14} {stat:>7.2f}  p={p:.4f}")
            print("leakage:", json.dumps(res.leakage, default=str)[:400])
            all_res.setdefault(target, {})[variant] = {
                "models": res.models,
                "dm": {k: {b: list(v) for b, v in d.items()}
                       for k, d in res.dm_vs_baselines.items()},
                "leakage": res.leakage,
                "n_folds": res.n_folds,
            }
            OUT.write_text(json.dumps(all_res, indent=2, default=str))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
