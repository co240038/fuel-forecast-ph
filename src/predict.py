"""Beta inference: train final direction model on all data, predict next week.

Model: multinomial logistic regression over {hike, rollback, flat}.
Magnitude = probability-weighted historical class mean (expected delta).
Explanation = top standardized feature contributions from the linear model.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import build_features, direction_label, driver_stats  # noqa: E402
from security import atomic_write_csv  # noqa: E402

logger = logging.getLogger(__name__)
_MAX_TUNE_CACHE_ENTRIES = 64

CLASSES = ["hike", "rollback", "flat"]
TARGETS = {"gasoline": "y_gasoline", "diesel": "y_diesel", "kerosene": "y_kerosene"}
MKT_CSV = ROOT / "data" / "raw" / "market_estimates.csv"


def _market_consensus(mkt: pd.DataFrame | None, forecast_date,
                      fuel: str) -> dict | None:
    """Street consensus for `fuel` in `forecast_date`, leakage-safe.

    Only estimates published within 5 days before the adjustment count —
    actuals-reports misassigned to this week publish ~7 days early (the day
    after the PREVIOUS Tuesday) and are filtered out. Rows without a
    `published` date (pre-column legacy) are kept: they only exist for past
    weeks where the live forecast can't reach them anyway.
    """
    if mkt is None or mkt.empty:
        return None
    m = mkt[(mkt["forecast_date"] == str(forecast_date.date()))
            & (mkt["fuel"] == fuel)]
    m = m.dropna(subset=["est_delta_low", "est_delta_high"])
    if m.empty:
        return None
    if "published" in m.columns:
        pub = pd.to_datetime(m["published"], errors="coerce")
        gap = (pd.Timestamp(forecast_date).normalize()
               - pub.dt.normalize()).dt.days
        m = m[gap.isna() | gap.between(0, 5)]
        if m.empty:
            return None
    all_mids = ((m["est_delta_low"] + m["est_delta_high"]) / 2).astype(float)
    all_dirs = all_mids.map(lambda v: direction_label(float(v)))
    # Outlets track the same MOPS data, so genuine estimates cluster within
    # ~₱0.50; a lone mid farther out is usually a mis-parsed sentence (e.g.
    # last week's actuals quoted as context). Consensus = largest cluster.
    overall_med = float(all_mids.median())
    best_key, best_m = None, None
    for v in all_mids.unique():
        cl = m[(all_mids - v).abs() <= 0.5]
        key = (len(cl), -abs(float(v) - overall_med))
        if best_key is None or key > best_key:
            best_key, best_m = key, cl
    m = best_m
    mids = ((m["est_delta_low"] + m["est_delta_high"]) / 2).astype(float)
    cons_dir = direction_label(float(mids.median()))
    n_src = m["source"].astype(str).str.split(":").str[0].nunique()
    return {"mid": float(mids.median()),
            "low": float(m["est_delta_low"].min()),
            "high": float(m["est_delta_high"].max()),
            "dir": cons_dir, "n_sources": int(n_src),
            "agreement": float((all_dirs == cons_dir).mean()),
            "rows": m}


# Each fuel's model only sees its OWN pump-price signal — a diesel forecast
# shouldn't be moved by unleaded (RON91) prices and vice versa. Kerosene has
# no GasWatch series, so it borrows diesel's as the closest distillate.
GW_SCOPE = {"y_gasoline": "gaswatch_unleaded",
            "y_diesel": "gaswatch_diesel",
            "y_kerosene": "gaswatch_diesel"}


def _feature_cols(df: pd.DataFrame, target: str) -> list[str]:
    others = {c for c in df.columns if c.startswith("y_")} - {target}
    cols = [
        c for c in df.columns
        if c != "effective_date" and c != target
        and not any(c == o or c.startswith(o + "_") for o in others)
    ]
    keep_gw = GW_SCOPE.get(target)
    if keep_gw:
        drop_gw = ("gaswatch_diesel" if keep_gw == "gaswatch_unleaded"
                   else "gaswatch_unleaded")
        cols = [c for c in cols if not c.startswith(drop_gw)]
    return cols


HALF_LIFE_CANDIDATES = [13.0, 26.0, 52.0, 104.0, np.inf]  # weeks; inf ≈ no decay


def _recency_weights(dates: pd.Series, half_life: float) -> pd.Series:
    """Exponential decay weights; half_life in weeks (1e9 = uniform)."""
    age_weeks = (dates.max() - dates).dt.days / 7.0
    if not np.isfinite(half_life):
        return pd.Series(1.0, index=dates.index)
    return 0.5 ** (age_weeks / half_life)


def train_direction_model(df: pd.DataFrame, target: str,
                          half_life: float = 52.0):
    """Return (pipeline, feat_cols, class_means, coef, class_order, scaler)."""
    feat = _feature_cols(df, target)
    X = df[feat].apply(pd.to_numeric, errors="coerce")
    ycls = np.array([direction_label(v) for v in df[target]])
    mask = ~(X.isna().any(axis=1) | pd.isna(df[target]))
    X, ycls, yv = X[mask], ycls[mask], df.loc[mask, target].astype(float)

    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    # recency weighting: exponential decay so the model adapts to regime
    # shifts (e.g. EO 110 crisis) instead of treating old data as equally
    # informative. half_life is tuned per fuel by tune_half_life().
    dates = pd.to_datetime(df.loc[mask, "effective_date"])
    weights = _recency_weights(dates, half_life)
    pipe.fit(X, ycls, logisticregression__sample_weight=weights)

    means = {
        c: (float(np.average(yv[ycls == c], weights=weights[ycls == c].to_numpy()))
            if np.any(ycls == c) else 0.0)
        for c in CLASSES
    }

    # explanation: |coef| x |z-score| summed across classes, signed by class prob
    scaler, clf = pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
    coef = clf.coef_  # (n_classes, n_feats), classes_ order may differ
    class_order = list(clf.classes_)
    return pipe, feat, means, coef, class_order, scaler


_TUNE_CACHE: dict = {}


def tune_half_life(
    sub: pd.DataFrame,
    target: str,
    *,
    window: int = 52,
    step: int = 4,
    min_origins: int = 4,
    use_cache: bool = True,
) -> tuple[float, float]:
    """Pick the recency half-life (weeks) with the best walk-forward direction
    accuracy on the most recent `window` weeks of `sub`. Returns (half_life, acc).

    This is what lets the model 'reweight itself': each fuel independently
    chooses how fast old data decays based only on its own past performance.
    """
    key = (target, len(sub), str(sub["effective_date"].iloc[-1]), window, step, min_origins)
    if use_cache and key in _TUNE_CACHE:
        return _TUNE_CACHE[key]
    n = len(sub)
    val_start = max(60, n - window)
    origins = list(range(val_start, n, step))
    if len(origins) < min_origins:
        result = (52.0, float("nan"))
        if use_cache:
            if len(_TUNE_CACHE) >= _MAX_TUNE_CACHE_ENTRIES:
                _TUNE_CACHE.clear()
            _TUNE_CACHE[key] = result
        return result
    best_hl, best_acc = 52.0, -1.0
    for hl in HALF_LIFE_CANDIDATES:
        correct = total = 0
        for i in origins:
            tr, te = sub.iloc[:i], sub.iloc[i:i + 1]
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
        # ties -> prefer the longer half-life (simpler, lower variance);
        # 1e9 (uniform) is the largest candidate so it wins ties naturally
        if acc > best_acc or (acc == best_acc and hl > best_hl):
            best_hl, best_acc = hl, acc
    result = (best_hl, best_acc)
    if use_cache:
        if len(_TUNE_CACHE) >= _MAX_TUNE_CACHE_ENTRIES:
            _TUNE_CACHE.clear()
        _TUNE_CACHE[key] = result
    return result


def _driver_features_asof() -> dict[str, float]:
    """Latest available driver values (Brent, USD/PHP) computed on ALL data —
    not just what's known at the last panel date. This is what makes the
    forecast use this week's market moves, not last Tuesday's."""
    out: dict[str, float] = {}
    raw = ROOT / "data" / "raw"
    for fname, prefix, cols in [
        ("eia_crude_daily.csv", "brent_usd_bbl", ["brent_usd_bbl"]),
        ("bsp_usdphp_daily.csv", "usdphp", ["usdphp"]),
    ]:
        path = raw / fname
        if not path.exists():
            continue
        d = pd.read_csv(path, parse_dates=["date"]).sort_values("date").set_index("date")
        if d.empty:
            continue
        for col in cols:
            if col in d.columns:
                out.update(driver_stats(d[col], col))
    # GasWatch PH weekly pump prices — same _last/_ma4 shape as the panel,
    # but the series is weekly so driver_stats' daily windows don't apply
    gw_path = raw / "gaswatch_prices.csv"
    if gw_path.exists():
        g = pd.read_csv(gw_path)
        avg = (g[g["scope"] == "metro_avg"]
               .pivot_table(index="week", columns="fuel",
                            values="price_php_l", aggfunc="last")
               .sort_index())
        for col, name in [("diesel", "gaswatch_diesel"),
                          ("unleaded", "gaswatch_unleaded")]:
            if col in avg.columns:
                s = avg[col].dropna().astype(float)
                if len(s):
                    out[f"{name}_last"] = float(s.iloc[-1])
                    out[f"{name}_ma4"] = float(s.tail(4).mean())
    return out


def _next_row_features(feat_df: pd.DataFrame, feat: list[str],
                       next_date: pd.Timestamp) -> pd.Series:
    """Feature vector for the UPCOMING adjustment: the synthetic last row
    (effective_date = next_date, targets NaN) so lag/rolling target features
    already include the newest actual adjustment. Driver columns the dummy
    row lacks are backfilled from the previous real row, then refreshed with
    the latest market data."""
    row = feat_df.iloc[-1][feat].copy()
    row = row.fillna(feat_df.iloc[-2][feat])
    # refresh driver columns with latest market data
    for k, v in _driver_features_asof().items():
        if k in row.index and pd.notna(v):
            row[k] = v
    # calendar for the forecast date
    row["weekofyear"] = int(next_date.isocalendar().week)
    row["month"] = int(next_date.month)
    row["quarter"] = int(next_date.quarter)
    row["is_q4"] = int(next_date.quarter == 4)
    return row


def predict_next(panel: pd.DataFrame) -> dict:
    """Predict next Tuesday's adjustment for all fuels. Returns JSON-able dict."""
    if panel.empty or "effective_date" not in panel.columns:
        raise ValueError("Weekly panel is empty or missing effective_date.")
    valid_dates = pd.to_datetime(panel["effective_date"], errors="coerce").dropna()
    if valid_dates.empty:
        raise ValueError("Weekly panel has no valid effective_date values.")
    last_date = pd.Timestamp(valid_dates.max())
    next_tue = last_date + pd.Timedelta(
        days=(1 - last_date.weekday()) % 7 or 7)
    # append an empty row for next_tue BEFORE feature engineering so lagged
    # and rolling target features roll forward to include the newest actual —
    # otherwise the forecast uses week-old adjustment lags
    ext = panel.reset_index(drop=True).copy()
    ext.loc[len(ext)] = {"effective_date": next_tue}
    df = build_features(ext).sort_values("effective_date").reset_index(drop=True)
    out = {"last_date": str(last_date.date()),
           "forecast_date": str(next_tue.date()), "fuels": {}}
    mkt = None
    if MKT_CSV.exists():
        try:
            mkt = pd.read_csv(MKT_CSV)
        except Exception as exc:
            logger.warning("Failed to read market estimates CSV: %s", type(exc).__name__)
            mkt = None
    for fuel, target in TARGETS.items():
        if target not in df.columns:
            continue
        sub = df.dropna(subset=[target]).reset_index(drop=True)
        if len(sub) < 60:
            continue
        try:
            half_life, val_acc = tune_half_life(sub, target)
            pipe, feat, means, coef, class_order, scaler = train_direction_model(
                sub, target, half_life=half_life)
        except Exception as exc:
            logger.warning("Model training failed for %s: %s", fuel, type(exc).__name__)
            out["fuels"][fuel] = {"error": "model unavailable"}
            continue
        # feature row for next_tue: lag/roll targets include the newest actual
        x_row = _next_row_features(df, feat, next_tue)
        if x_row.isna().any():
            out["fuels"][fuel] = {"error": "latest feature row incomplete"}
            continue
        X_last = x_row.to_frame().T
        proba = pipe.predict_proba(X_last)[0]
        classes = list(pipe.named_steps["logisticregression"].classes_)
        pmap = dict(zip(classes, proba))
        direction = max(pmap, key=pmap.get)
        expected = float(sum(pmap.get(c, 0.0) * means.get(c, 0.0) for c in CLASSES))

        # street-consensus blend: estimates for THIS forecast week are
        # published before the adjustment, so they're legitimate inputs.
        # Blend weight grows with the number of independent outlets; the
        # pre-blend call is kept as model_direction for the scorecard/UI.
        model_direction = direction
        model_expected = expected
        cons = _market_consensus(mkt, next_tue, fuel)
        if cons is not None:
            blend_w = min(0.6, 0.2 + 0.1 * cons["n_sources"])
            peak = 0.6 + 0.3 * cons["agreement"]
            p_cons = {c: (1 - peak) / 2 for c in CLASSES}
            p_cons[cons["dir"]] = peak
            p_final = {c: (1 - blend_w) * pmap.get(c, 0.0) + blend_w * p_cons[c]
                       for c in CLASSES}
            s = sum(p_final.values())
            pmap = {c: v / s for c, v in p_final.items()}
            direction = max(pmap, key=pmap.get)
            expected = ((1 - blend_w) * model_expected
                        + blend_w * cons["mid"])

        # feature contributions: sum_c p_c * w_c[f] * z_f
        # w_c = coef row for class c; binary LR stores one row for classes_[1],
        # so classes_[0] gets the negated row.
        z = scaler.transform(X_last[feat])[0]
        n_cls = len(class_order)
        weights = {}
        if n_cls == 2:
            weights[class_order[1]] = coef[0]
            weights[class_order[0]] = -coef[0]
        else:
            for i, c in enumerate(class_order):
                weights[c] = coef[i]
        contrib = np.zeros(len(feat))
        for c, w in weights.items():
            contrib += pmap.get(c, 0.0) * w * z
        top = np.argsort(-np.abs(contrib))[:5]
        drivers = [
            {"feature": feat[i], "contribution": round(float(contrib[i]), 3)}
            for i in top if abs(contrib[i]) > 1e-6
        ]
        out["fuels"][fuel] = {
            "direction": direction,
            "direction_label": {"hike": "increase", "rollback": "decrease", "flat": "little/no change"}[direction],
            "probabilities": {c: round(float(pmap.get(c, 0.0)), 3) for c in CLASSES},
            "expected_delta_php_l": round(expected, 2),
            "class_mean_deltas": {c: round(means[c], 2) for c in CLASSES},
            "top_drivers": drivers,
            "n_train_weeks": int(len(sub)),
            "recency_half_life_weeks": (None if not np.isfinite(half_life)
                                        else round(float(half_life), 1)),
            "tuning_val_accuracy": (None if not np.isfinite(val_acc)
                                    else round(float(val_acc), 3)),
        }
        if cons is not None:
            out["fuels"][fuel]["model_direction"] = model_direction
            out["fuels"][fuel]["market_blend"] = {
                "weight": round(blend_w, 2), "n_sources": cons["n_sources"],
                "mid": round(cons["mid"], 2),
                "low": round(cons["low"], 2), "high": round(cons["high"], 2),
                "dir": cons["dir"], "agreement": round(cons["agreement"], 2)}
    return out


PRED_LOG = ROOT / "data" / "processed" / "prediction_log.csv"


def log_predictions(pred: dict) -> int:
    """Append this forecast to prediction_log.csv (deduped per fuel+week).

    Lets us grade the model after the actual adjustment is announced.
    """
    rows = []
    fdate = pred.get("forecast_date") or pred.get("last_date")
    for fuel, info in pred.get("fuels", {}).items():
        if "direction" not in info:
            continue
        mb = info.get("market_blend") or {}
        rows.append({
            "forecast_date": fdate,
            "logged_at": pd.Timestamp.now().isoformat(timespec="seconds"),
            "fuel": fuel,
            "direction": info["direction"],
            "model_dir": info.get("model_direction"),
            "expected_delta": info["expected_delta_php_l"],
            "p_hike": info["probabilities"].get("hike"),
            "p_rollback": info["probabilities"].get("rollback"),
            "p_flat": info["probabilities"].get("flat"),
            "mkt_weight": mb.get("weight"),
            "mkt_mid": mb.get("mid"),
        })
    if not rows:
        return 0
    new = pd.DataFrame(rows)
    if PRED_LOG.exists():
        old = pd.read_csv(PRED_LOG)
        merged = pd.concat([old, new], ignore_index=True)
        merged = merged.drop_duplicates(subset=["forecast_date", "fuel"], keep="last")
    else:
        merged = new
    atomic_write_csv(merged, PRED_LOG, sanitize=True)
    return len(new)


if __name__ == "__main__":
    panel = pd.read_csv(ROOT / "data" / "processed" / "weekly_panel.csv",
                        parse_dates=["effective_date"])
    import json
    p = predict_next(panel)
    print(json.dumps(p, indent=2))
    print("logged:", log_predictions(p))
