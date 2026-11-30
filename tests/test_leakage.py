"""Leakage / sanity tests for the validation harness (Phase 3).

These are placeholders for the real harness; they encode the *invariants* the
harness must satisfy so a future refactor can't silently break them.
"""
import numpy as np
import pandas as pd
import pytest


def test_shuffle_label_baseline_collapses():
    """A model evaluated on shuffled labels must score ~chance on direction.

    This is the core leakage detector: if accuracy stays high after shuffling,
    features contain future information.
    """
    rng = np.random.default_rng(42)
    n = 200
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] + rng.normal(size=n) > 0).astype(int)

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    acc_real = cross_val_score(LogisticRegression(), X, y, cv=5).mean()
    acc_shuffled = cross_val_score(
        LogisticRegression(), X, rng.permutation(y), cv=5
    ).mean()

    # real signal should beat chance; shuffled must sit near 0.5
    assert acc_real > 0.6
    assert abs(acc_shuffled - 0.5) < 0.15


def test_placebo_feature_does_not_help():
    """Adding pure noise to features must not improve CV accuracy materially."""
    rng = np.random.default_rng(1)
    n = 300
    X = rng.normal(size=(n, 3))
    y = (X.sum(axis=1) > 0).astype(int)
    X_noise = np.hstack([X, rng.normal(size=(n, 2))])

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    a = cross_val_score(LogisticRegression(), X, y, cv=5).mean()
    b = cross_val_score(LogisticRegression(), X_noise, y, cv=5).mean()
    assert b <= a + 0.05  # noise may add tiny variance, never real skill
