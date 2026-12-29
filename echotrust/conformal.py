"""Class-conditional conformal tests for frame trust.

Convention: a trust score s is larger when the frame looks LESS trustworthy.

Two calibration pools, both scored by a fixed segmentation model that never saw them:
  ok   : frames whose segmentation meets the clinical tolerance (vs the reference)
  fail : frames whose segmentation does not

Rejecting a frame when its conformal p-value against the ok pool is <= alpha bounds the
false-alarm rate on acceptable frames by alpha (finite sample, exchangeable ok frames).
Accepting a frame only when its p-value against the fail pool is <= beta bounds the miss
rate (a failed frame passed as trusted) by beta. The two tests give a three-way decision:
trust, review, reject.
"""
from __future__ import annotations
import numpy as np


def pvalues_upper(cal: np.ndarray, test: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Conformal p-value that test is as LARGE as the calibration scores.

    p = (1 + #{cal >= s}) / (n + 1); with rng, ties are broken at random (exact validity).
    Small p means the test score is unusually large for the calibration pool.
    """
    cal = np.sort(np.asarray(cal, float))
    test = np.asarray(test, float)
    n = cal.size
    gt = n - np.searchsorted(cal, test, side="right")      # #{cal > s}
    if rng is None:
        ge = n - np.searchsorted(cal, test, side="left")   # #{cal >= s}
        return (1.0 + ge) / (n + 1.0)
    eq = (n - np.searchsorted(cal, test, side="left")) - gt
    u = rng.random(test.shape)
    return (gt + u * (1.0 + eq)) / (n + 1.0)


def pvalues_lower(cal: np.ndarray, test: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Conformal p-value that test is as SMALL as the calibration scores."""
    return pvalues_upper(-np.asarray(cal, float), -np.asarray(test, float), rng)


def benjamini_hochberg(p: np.ndarray, q: float) -> np.ndarray:
    """BH step-up; returns a boolean mask of rejections at level q."""
    p = np.asarray(p, float)
    m = p.size
    order = np.argsort(p)
    thresh = q * np.arange(1, m + 1) / m
    below = p[order] <= thresh
    rej = np.zeros(m, bool)
    if below.any():
        k = np.max(np.nonzero(below)[0])
        rej[order[: k + 1]] = True
    return rej


TRUST, REVIEW, REJECT, EMPTY = "trust", "review", "reject", "empty"


def three_way(s_test, s_ok_cal, s_fail_cal, alpha: float, beta: float, rng=None):
    """Class-conditional (Mondrian) conformal prediction set over {ok, fail}.

    ok   in set  iff p_ok   > alpha  (p_ok   from pvalues_upper vs ok pool)
    fail in set  iff p_fail > beta   (p_fail from pvalues_lower vs fail pool)
    set {ok} -> trust, {fail} -> reject, {ok, fail} -> review, {} -> empty (treated as review).
    Guarantees (exchangeable within class): P(ok frame gets reject or empty) <= alpha;
    P(fail frame gets trust or empty) <= beta.
    """
    p_ok = pvalues_upper(s_ok_cal, s_test, rng)
    p_fail = pvalues_lower(s_fail_cal, s_test, rng)
    ok_in = p_ok > alpha
    fail_in = p_fail > beta
    out = np.empty(np.shape(s_test), dtype=object)
    out[ok_in & ~fail_in] = TRUST
    out[~ok_in & fail_in] = REJECT
    out[ok_in & fail_in] = REVIEW
    out[~ok_in & ~fail_in] = EMPTY
    return out, p_ok, p_fail


def min_pool_size(level: float) -> int:
    """Smallest calibration pool for which a level-`level` conformal test can ever reject."""
    return int(np.ceil(1.0 / level - 1.0))


def weighted_pvalues_upper(cal, w_cal, test, w_test):
    """Weighted conformal p-value (Tibshirani et al. 2019 style) under covariate shift.

    w are likelihood ratios dQ/dP of each frame's covariates (e.g. image-quality class mix).
    p = (sum_i w_i 1{cal_i >= s} + w_test) / (sum_i w_i + w_test).
    """
    cal = np.asarray(cal, float); w_cal = np.asarray(w_cal, float)
    test = np.atleast_1d(np.asarray(test, float)); w_test = np.broadcast_to(np.asarray(w_test, float), test.shape)
    ge = (cal[None, :] >= test[:, None]) * w_cal[None, :]
    return (ge.sum(1) + w_test) / (w_cal.sum() + w_test)


def selective_threshold_cp(s_cal, fail_cal, eps: float, delta: float, grid=None):
    """Most permissive acceptance threshold t (accept if s <= t) such that the joint risk
    P(accept and fail) <= eps with probability >= 1 - delta, by fixed-sequence testing
    from the strictest threshold (Learn then Test, Angelopoulos et al.) with exact
    binomial p-values. Returns (t, accepted_fraction_on_cal) or (None, 0)."""
    from scipy.stats import binom
    s_cal = np.asarray(s_cal, float); fail_cal = np.asarray(fail_cal, bool)
    n = s_cal.size
    if grid is None:
        grid = np.unique(s_cal)
    best = None
    for t in np.sort(grid):                       # strictest first
        k = int(np.sum((s_cal <= t) & fail_cal))  # accepted failures
        p = binom.cdf(k, n, eps)                  # H0: risk > eps
        if p <= delta:
            best = t
        else:
            break
    if best is None:
        return None, 0.0
    return best, float(np.mean(s_cal <= best))
