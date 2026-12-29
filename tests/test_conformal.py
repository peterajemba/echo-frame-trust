"""Run: python3 -I tests/test_conformal.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from echotrust import conformal as cf
from echotrust.metrics import dice, hausdorff, roc_auc


def test_validity_exact():
    rng = np.random.default_rng(0); n, alpha, R = 49, 0.1, 40000
    hits = 0
    for _ in range(R):
        cal = rng.normal(size=n); s = rng.normal()
        hits += cf.pvalues_upper(cal, np.array([s]))[0] <= alpha
    expected = np.floor(alpha * (n + 1)) / (n + 1)          # = 0.1 exactly here
    assert abs(hits / R - expected) < 4 * np.sqrt(expected * (1 - expected) / R), hits / R


def test_randomized_ties():
    rng = np.random.default_rng(1); n, alpha, R = 30, 0.2, 40000
    hits = 0
    for _ in range(R):
        cal = rng.integers(0, 3, n).astype(float); s = float(rng.integers(0, 3))
        hits += cf.pvalues_upper(cal, np.array([s]), rng)[0] <= alpha
    assert abs(hits / R - alpha) < 4 * np.sqrt(alpha * (1 - alpha) / R), hits / R


def test_bh():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert cf.benjamini_hochberg(p, 0.05).sum() == 2


def test_three_way_and_weights():
    rng = np.random.default_rng(2)
    ok, fl = rng.normal(0, 1, 500), rng.normal(3, 1, 500)
    dec, _, _ = cf.three_way(np.array([-1.0, 1.5, 5.0]), ok, fl, 0.05, 0.05)
    assert list(dec) == ["trust", "review", "reject"], dec
    p1 = cf.pvalues_upper(ok, np.array([0.5]))[0]
    pw = cf.weighted_pvalues_upper(ok, np.ones(500), np.array([0.5]), 1.0)[0]
    assert abs(p1 - pw) < 1e-12
    assert cf.min_pool_size(0.05) == 19


def test_metrics():
    a = np.zeros((20, 20), bool); a[5:15, 5:15] = True
    b = np.zeros_like(a); b[5:15, 7:17] = True
    assert abs(dice(a, b) - 0.8) < 1e-9 and hausdorff(a, b) == 2.0
    assert roc_auc([0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1]) == 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("pass", name)
