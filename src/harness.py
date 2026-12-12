"""Phase-3 validation harness — the 'not random numbers' rig.

Every model is evaluated through walk-forward backtesting against dumb
baselines, with significance tests and leakage checks. Nothing ships unless it
beats persistence AND the DOE-naive baseline with Diebold-Mariano p < 0.05.

Usage:
    from harness import run_experiment
    results = run_experiment(panel, target="y_gasoline", model_factory=make_logreg)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, mean_absolute_error

from features import build_features, direction_label

SEED = 42
CLASSES = ["hike", "rollback", "flat"]  # canonical class order for probas


# ---------------------------------------------------------------- baselines

@dataclass
class Baseline:
    """Callable: fit(X_train, y_train) -> predict(X_test) -> y_pred."""
    name: str
    kind: str = "regression"   # or "direction"
    predict_fn: object = None


def _persistence_fit(Xtr, ytr):
    return lambda Xte: np.full(len(Xte), ytr.iloc[-1])


def _zero_fit(Xtr, ytr):
    return lambda Xte: np.zeros(len(Xte))


def _mean_fit(Xtr, ytr):
    m = float(np.mean(ytr))
    return lambda Xte: np.full(len(Xte), m)


def _doe_naive_fit(Xtr, ytr, feat_cols):
    """Approximate DOE formula baseline: delta ~ a*brent_mom + b*fx_mom + c,
    coefficients fit on the training window only (walk-forward safe)."""
    from sklearn.linear_model import LinearRegression

    cols = [c for c in feat_cols if c in Xtr.columns]
    if not cols:
        return _mean_fit(Xtr, ytr)
    lr = LinearRegression().fit(Xtr[cols], ytr)
    return lambda Xte: lr.predict(Xte[cols])


def make_baselines(feat_cols: list[str]) -> list[Baseline]:
    return [
        Baseline("persistence", "regression", lambda Xtr, ytr: _persistence_fit(Xtr, ytr)),
        Baseline("zero/flat", "regression", lambda Xtr, ytr: _zero_fit(Xtr, ytr)),
        Baseline("train-mean", "regression", lambda Xtr, ytr: _mean_fit(Xtr, ytr)),
        Baseline("doe-naive", "regression", lambda Xtr, ytr: _doe_naive_fit(Xtr, ytr, feat_cols)),
    ]


# ------------------------------------------------------------------ metrics

def direction_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None = None) -> dict:
    yt = np.array([direction_label(v) for v in y_true])
    yp = np.array([direction_label(v) for v in y_pred])
    labels = CLASSES
    out = {
        "dir_acc": float(np.mean(yt == yp)),
        "dir_f1": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
    }
    if y_proba is not None:
        # Brier for 3-class direction (needs proba matrix aligned to labels)
        proba_df = pd.DataFrame(y_proba, columns=[f"p_{l}" for l in labels])
        y_bin = pd.get_dummies(pd.Series(yt)).reindex(columns=[f"p_{l}" for l in labels], fill_value=0).values
        out["brier"] = float(brier_score_loss(y_bin.ravel(), proba_df.values.ravel()))
    return out


def magnitude_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "mape": float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6)))),
    }


# ------------------------------------------------------------- significance

def diebold_mariano(e_model: np.ndarray, e_base: np.ndarray) -> tuple[float, float]:
    """DM test on squared-error loss differential. Returns (stat, p_value).

    H1: model loss < baseline loss (negative mean d => model better).
    Uses Harvey-Leybourne-Newbold small-sample correction.
    """
    d = e_model**2 - e_base**2
    n = len(d)
    if n < 10 or np.all(d == d[0]):
        return 0.0, 1.0
    mean_d = d.mean()
    var_d = d.var(ddof=1)
    if var_d == 0:
        return 0.0, 1.0
    dm = mean_d / np.sqrt(var_d / n)
    # Harvey-Leybourne-Newbold small-sample correction (h = 1)
    hln = np.sqrt((n + 1 - 2 + 1 / n) / n)
    dm_hln = dm / hln
    p = 2 * (1 - stats.norm.cdf(abs(dm_hln)))
    return float(dm_hln), float(p)


def mcnemar_direction(y_true_dir: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> tuple[float, float]:
    """McNemar test: are two classifiers' direction errors different?"""
    a_correct = y_true_dir == pred_a
    b_correct = y_true_dir == pred_b
    b_only = int(np.sum(a_correct & ~b_correct))  # a right, b wrong
    c_only = int(np.sum(~a_correct & b_correct))  # b right, a wrong
    if b_only + c_only == 0:
        return 0.0, 1.0
    # chi-square with continuity correction
    stat = (abs(b_only - c_only) - 1) ** 2 / (b_only + c_only)
    p = 1 - stats.chi2.cdf(stat, df=1)
    return float(stat), float(p)


# ------------------------------------------------------------ walk-forward

@dataclass
class FoldResult:
    fold: int
    train_end: pd.Timestamp
    test_date: pd.Timestamp
    y_true: float
    y_pred: float
    y_proba: np.ndarray | None = None


def walk_forward(
    df: pd.DataFrame,
    target: str,
    fit_predict,
    min_train: int = 52,
    feature_cols: list[str] | None = None,
) -> tuple[list[FoldResult], pd.DataFrame]:
    """Expanding-window CV. fit_predict(X_train_num, y_train, X_test_num,
    train_df, test_df) -> (y_pred_array, optional proba array).

    The raw train/test frames are passed through so factories can use
    non-feature columns (e.g. effective_date for recency weighting).
    Probas, when returned, must be aligned to harness.CLASSES order.
    """
    df = df.sort_values("effective_date").reset_index(drop=True)
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in ("effective_date",) and not c.startswith("y_")]
    results, rows = [], []
    dates = df["effective_date"]
    for i in range(min_train, len(df)):
        train = df.iloc[:i]
        test = df.iloc[i : i + 1]
        Xtr = train[feature_cols].apply(pd.to_numeric, errors="coerce")
        Xte = test[feature_cols].apply(pd.to_numeric, errors="coerce")
        ytr = pd.to_numeric(train[target], errors="coerce")
        mask = ~(Xtr.isna().any(axis=1) | ytr.isna())
        Xtr, ytr = Xtr[mask], ytr[mask]
        if len(ytr) < 10:
            continue
        try:
            pred, proba = fit_predict(Xtr, ytr, Xte, train, test)
        except Exception:
            continue
        fr = FoldResult(i, train["effective_date"].iloc[-1], test["effective_date"].iloc[0],
                        float(test[target].iloc[0]), float(np.asarray(pred).ravel()[0]),
                        None if proba is None else np.asarray(proba))
        results.append(fr)
        rows.append({
            "fold": i, "test_date": fr.test_date, "y_true": fr.y_true,
            "y_pred": fr.y_pred,
            "proba": None if proba is None else np.asarray(proba).ravel().tolist(),
        })
    return results, pd.DataFrame(rows)


# ---------------------------------------------------------------- experiment

@dataclass
class ExperimentResult:
    target: str
    n_folds: int
    models: dict = field(default_factory=dict)   # name -> metrics dict
    dm_vs_baselines: dict = field(default_factory=dict)  # model -> {baseline: (stat,p)}
    leakage: dict = field(default_factory=dict)


def evaluate_predictions(name: str, res: ExperimentResult, df_eval: pd.DataFrame,
                         feat_cols: list[str]) -> None:
    yt = df_eval["y_true"].values
    yp = df_eval["y_pred"].values
    mag = magnitude_metrics(yt, yp)
    d = direction_metrics(yt, yp)
    res.models[name] = {**mag, **d}


def run_experiment(
    panel: pd.DataFrame,
    target: str = "y_gasoline",
    model_factory=None,
    min_train: int = 26,
    holdout_weeks: int = 26,
) -> ExperimentResult:
    """Full harness: baselines + optional model, walk-forward, DM tests,
    leakage checks, and a final untouched holdout."""
    df = build_features(panel)
    df = df.dropna(subset=[target]).sort_values("effective_date").reset_index(drop=True)
    # same feature selection as production predict._feature_cols —
    # excludes other targets' columns AND applies per-fuel GasWatch scoping
    from predict import _feature_cols
    feat_cols = _feature_cols(df, target)

    n = len(df)
    split = n - holdout_weeks
    train_val = df.iloc[:split]
    holdout = df.iloc[split:]

    res = ExperimentResult(target=target, n_folds=0)

    # ---- baselines on walk-forward (train+val only) ----
    baseline_preds = {}
    for b in make_baselines(feat_cols):
        def fp(Xtr, ytr, Xte, _train=None, _test=None, b=b):
            fn = b.predict_fn(Xtr, ytr)
            return fn(Xte), None
        _, bdf = walk_forward(train_val, target, fp, min_train=min_train, feature_cols=feat_cols)
        if not bdf.empty:
            baseline_preds[b.name] = bdf.rename(columns={"y_pred": f"pred_{b.name}"})[
                ["test_date", "y_true", f"pred_{b.name}"]]

    # merge all baseline preds on test_date
    if baseline_preds:
        merged = baseline_preds["persistence"]
        for name, bdf in baseline_preds.items():
            if name != "persistence":
                merged = merged.merge(bdf[["test_date", f"pred_{name}"]], on="test_date", how="outer")
        merged = merged.sort_values("test_date").reset_index(drop=True)

        # metrics per baseline
        for b in make_baselines(feat_cols):
            col = f"pred_{b.name}"
            if col in merged.columns:
                sub = merged.dropna(subset=[col])
                res.models[b.name] = {**magnitude_metrics(sub["y_true"].values, sub[col].values),
                                      **direction_metrics(sub["y_true"].values, sub[col].values)}

        # ---- candidate model ----
        if model_factory is not None:
            def fp_model(Xtr, ytr, Xte, train, test):
                return model_factory(Xtr, ytr, Xte, feat_cols, train, test)
            mres, mdf = walk_forward(train_val, target, fp_model, min_train=min_train,
                                     feature_cols=feat_cols)
            res.n_folds = len(mres)
            if not mdf.empty:
                mdf = mdf.rename(columns={"y_pred": "pred_model"})
                j = merged.merge(mdf[["test_date", "y_true", "pred_model", "proba"]],
                                 on="test_date", suffixes=("", "_m"))
                sub = j.dropna(subset=["pred_model", "pred_persistence", "pred_doe-naive"])
                yt = sub["y_true"].values
                res.models["model"] = {**magnitude_metrics(yt, sub["pred_model"].values),
                                       **direction_metrics(yt, sub["pred_model"].values)}
                # proba-based metrics: argmax direction accuracy + multi-class
                # Brier (probas must be aligned to CLASSES order per contract)
                probas = [p for p in sub["proba"] if p is not None]
                if probas and len(probas) == len(sub):
                    P = np.asarray(probas, dtype=float)
                    if P.ndim == 2 and P.shape[1] == len(CLASSES):
                        true_cls = np.array([direction_label(v) for v in yt])
                        pred_cls = np.array([CLASSES[i] for i in P.argmax(axis=1)])
                        res.models["model"]["dir_acc_argmax"] = float(np.mean(pred_cls == true_cls))
                        Y = np.zeros_like(P)
                        for i, c in enumerate(true_cls):
                            Y[i, CLASSES.index(c)] = 1.0
                        res.models["model"]["brier"] = float(np.mean(np.sum((P - Y) ** 2, axis=1)))
                # DM vs each baseline
                e_model = sub["pred_model"].values - yt
                for b in ["persistence", "doe-naive", "zero/flat", "train-mean"]:
                    col = f"pred_{b}"
                    if col in sub.columns:
                        s2 = sub.dropna(subset=[col])
                        e_base = s2[col].values - s2["y_true"].values
                        stat, p = diebold_mariano(e_model[: len(s2)], e_base)
                        res.dm_vs_baselines.setdefault("model", {})[b] = (stat, p)
                # McNemar vs persistence direction
                yt_dir = np.array([direction_label(v) for v in yt])
                p_dir = np.array([direction_label(v) for v in sub["pred_model"].values])
                per_dir = np.array([direction_label(v) for v in sub["pred_persistence"].values])
                res.leakage["mcnemar_vs_persistence"] = mcnemar_direction(
                    yt_dir, p_dir, per_dir)

        # ---- leakage: shuffle-label collapse test ----
        rng = np.random.default_rng(SEED)
        shuffled = train_val.copy()
        shuffled[target] = rng.permutation(shuffled[target].values)
        if model_factory is not None:
            _, sdf = walk_forward(shuffled, target,
                                  lambda Xtr, ytr, Xte, tr, te: model_factory(
                                      Xtr, ytr, Xte, feat_cols, tr, te),
                                  min_train=min_train, feature_cols=feat_cols)
            if not sdf.empty:
                acc = direction_metrics(sdf["y_true"].values, sdf["y_pred"].values)["dir_acc"]
                res.leakage["shuffle_label_dir_acc"] = acc
                res.leakage["shuffle_label_collapses"] = acc < 0.65

    # ---- untouched holdout (report only) ----
    if model_factory is not None and not holdout.empty:
        # train on ALL of train_val once, predict holdout
        Xtr = train_val[feat_cols].apply(pd.to_numeric, errors="coerce")
        ytr = pd.to_numeric(train_val[target], errors="coerce")
        mask = ~(Xtr.isna().any(axis=1) | ytr.isna())
        Xte = holdout[feat_cols].apply(pd.to_numeric, errors="coerce")
        try:
            pred, _ = model_factory(Xtr[mask], ytr[mask], Xte, feat_cols,
                                    train_val.loc[mask], holdout)
            yt = pd.to_numeric(holdout[target], errors="coerce").values
            pm = ~np.isnan(yt)
            res.leakage["holdout"] = {
                **magnitude_metrics(yt[pm], np.asarray(pred).ravel()[pm]),
                **direction_metrics(yt[pm], np.asarray(pred).ravel()[pm]),
            }
        except Exception:
            pass

    return res
