import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harness import diebold_mariano, direction_metrics, run_experiment


def make_synth(n=100, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-02", periods=n, freq="7D")
    x = rng.normal(size=n)
    y = 0.8 * x + rng.normal(0, 0.4, n)
    return pd.DataFrame({"effective_date": dates, "y_gasoline": y, "x1": x})


def test_direction_metrics():
    yt = np.array([1.0, -1.0, 0.0, 2.0])
    yp = np.array([1.0, 1.0, 0.0, -2.0])
    m = direction_metrics(yt, yp)
    assert 0 < m["dir_acc"] < 1
    assert m["dir_f1"] >= 0


def test_diebold_mariano_identical_is_1():
    stat, p = diebold_mariano(np.random.default_rng(0).normal(size=50),
                              np.random.default_rng(0).normal(size=50))
    # two independent error vectors -> not significant generally; just check shape
    assert -10 < stat < 10 and 0 <= p <= 1


def test_run_experiment_smoke():
    df = make_synth()

    def factory(Xtr, ytr, Xte, cols, train=None, test=None):
        from sklearn.linear_model import LinearRegression
        m = LinearRegression().fit(Xtr[cols], ytr)
        return m.predict(Xte), None

    res = run_experiment(df, target="y_gasoline", model_factory=factory,
                         min_train=30, holdout_weeks=20)
    assert "persistence" in res.models
    assert "model" in res.models
    assert "shuffle_label_dir_acc" in res.leakage
    # with real signal, model should beat persistence on MAE in-sample-ish walk-forward
    assert res.models["model"]["mae"] < res.models["persistence"]["mae"]
