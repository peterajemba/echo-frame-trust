"""Segmentation and detection metrics."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi

LABELS = {"lv": 1, "myo": 2, "la": 3}   # CAMUS convention: 1 LV endo, 2 LV epi ring (myocardium), 3 LA


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool); b = b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def _border(m):
    return m & ~ndi.binary_erosion(m)


def hausdorff(a: np.ndarray, b: np.ndarray, spacing=(1.0, 1.0)) -> float:
    """Symmetric Hausdorff distance between mask borders, in the units of spacing."""
    a = a.astype(bool); b = b.astype(bool)
    if not a.any() and not b.any():
        return 0.0
    if not a.any() or not b.any():
        return float("inf")
    da = ndi.distance_transform_edt(~_border(a), sampling=spacing)
    db = ndi.distance_transform_edt(~_border(b), sampling=spacing)
    return float(max(da[_border(b)].max(), db[_border(a)].max()))


def frame_failure(pred, ref, spacing=(1.0, 1.0), dice_min=0.80, hd_max_mm=None, label=1):
    """A frame fails when the LV endocardium Dice falls below dice_min or (optionally) its
    Hausdorff distance exceeds hd_max_mm. Thresholds are analysis choices, varied in a
    sensitivity analysis; they are not results."""
    d = dice(pred == label, ref == label)
    h = hausdorff(pred == label, ref == label, spacing) if hd_max_mm is not None else np.nan
    fail = d < dice_min or (hd_max_mm is not None and h > hd_max_mm)
    return bool(fail), d, h


def roc_auc(score, positive):
    """AUROC of score for detecting positives (ties count half)."""
    from scipy.stats import rankdata
    score = np.asarray(score, float); positive = np.asarray(positive, bool)
    n1, n0 = positive.sum(), (~positive).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def aurc(score, loss):
    """Area under the risk-coverage curve: accept frames from most to least trusted
    (lowest score first) and average the selective risk over coverages."""
    order = np.argsort(np.asarray(score, float), kind="stable")
    l = np.asarray(loss, float)[order]
    risk = np.cumsum(l) / np.arange(1, l.size + 1)
    return float(risk.mean())


def tpr_at_far(score, positive, far=0.05):
    """Fraction of failures flagged when the threshold is set so that a fraction `far`
    of acceptable frames is flagged (empirical, for comparing scores on equal footing)."""
    score = np.asarray(score, float); positive = np.asarray(positive, bool)
    t = np.quantile(score[~positive], 1 - far, method="higher")
    return float(np.mean(score[positive] > t))
