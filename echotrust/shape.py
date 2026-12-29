"""Anatomical plausibility features of an apical-view LV/myocardium/LA label map.
Simple, interpretable checks in the spirit of the anatomical criteria used on CAMUS
(Leclerc et al. 2019 MIDL; Painchaud et al. TMI 2020); our own simplified versions."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi


def _ncomp(m):
    return int(ndi.label(m)[1])


def _holes(m):
    return int(ndi.label(ndi.binary_fill_holes(m) & ~m)[1])


def _convexity(m):
    """Area / convex-hull area (1 = convex)."""
    from scipy.spatial import ConvexHull
    pts = np.argwhere(m)
    if len(pts) < 5:
        return 0.0
    try:
        hull = ConvexHull(pts)
    except Exception:
        return 0.0
    return float(m.sum() / max(hull.volume, 1.0))


def features(lab: np.ndarray) -> dict:
    lv, myo, la = lab == 1, lab == 2, lab == 3
    f = {}
    for name, m in (("lv", lv), ("myo", myo), ("la", la)):
        f[f"{name}_area"] = float(m.sum())
        f[f"{name}_extra_comp"] = max(_ncomp(m) - 1, 0) if m.any() else 1
        f[f"{name}_holes"] = _holes(m) if m.any() else 0
    f["lv_convexity"] = _convexity(lv) if lv.any() else 0.0
    # fraction of the LV border that touches background directly (should be covered by
    # myocardium except at the mitral plane, where it meets the LA)
    if lv.any():
        ring = ndi.binary_dilation(lv) & ~lv
        f["lv_bg_contact"] = float(np.mean(lab[ring] == 0))
        f["lv_la_contact"] = float(np.mean(lab[ring] == 3))
    else:
        f["lv_bg_contact"], f["lv_la_contact"] = 1.0, 0.0
    return f


def implausibility(lab: np.ndarray) -> float:
    """A single count-like score: number of failed checks (larger = less plausible)."""
    f = features(lab)
    checks = [
        f["lv_extra_comp"] > 0, f["myo_extra_comp"] > 0, f["la_extra_comp"] > 0,
        f["lv_holes"] > 0, f["myo_holes"] > 1, f["la_holes"] > 0,
        f["lv_convexity"] < 0.85, f["lv_bg_contact"] > 0.15, f["lv_la_contact"] == 0.0,
    ]
    # continuous tie-breaker so the score is rarely tied
    return float(sum(checks)) + 0.5 * f["lv_bg_contact"] + 0.5 * (1 - f["lv_convexity"])
