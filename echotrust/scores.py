"""Frame trust scores. Every score is larger when the frame looks less trustworthy.

Baselines from the model's own confidence:
  msp      1 - mean max-softmax over the predicted LV
  entropy  mean predictive entropy in a band around the predicted LV border
Stronger reference scores:
  ens_dice 1 - mean pairwise LV Dice across ensemble members (Roy et al. 2019; the best
           simple baseline in Zenk et al. 2024)
  shape    anatomical implausibility of the predicted label map
Combined:
  learned  logistic combination of the above, fitted on a split disjoint from the
           conformal calibration pool
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from .metrics import dice
from .shape import implausibility


def base_scores(probs_members: list[np.ndarray]) -> dict[str, np.ndarray]:
    """probs_members: list over ensemble members of (N, C, H, W) softmax arrays."""
    P = np.mean(probs_members, 0)                      # ensemble mean
    lab = P.argmax(1)
    N = P.shape[0]
    msp = np.empty(N); ent = np.empty(N); ens = np.empty(N); shp = np.empty(N)
    member_labs = [p.argmax(1) for p in probs_members]
    H = -(P * np.log(np.clip(P, 1e-8, 1))).sum(1)      # (N,H,W)
    for i in range(N):
        lv = lab[i] == 1
        msp[i] = 1 - (P[i].max(0)[lv].mean() if lv.any() else 0.0)
        band = (ndi.binary_dilation(lv, iterations=3) & ~ndi.binary_erosion(lv, iterations=3)) if lv.any() else np.ones_like(lv)
        ent[i] = H[i][band].mean()
        if len(member_labs) > 1:
            ds = [dice(member_labs[a][i] == 1, member_labs[b][i] == 1)
                  for a in range(len(member_labs)) for b in range(a + 1, len(member_labs))]
            ens[i] = 1 - float(np.mean(ds))
        else:
            ens[i] = np.nan
        shp[i] = implausibility(lab[i])
    return {"msp": msp, "entropy": ent, "ens_dice": ens, "shape": shp}, lab


def fit_combiner(S: dict[str, np.ndarray], fail: np.ndarray, keys=("msp", "entropy", "ens_dice", "shape"), l2=1.0):
    """Logistic regression on standardized, log-transformed scores (Newton/IRLS, no sklearn)."""
    Z = np.column_stack([np.log1p(np.maximum(S[k], 0)) for k in keys])
    mu, sd = Z.mean(0), Z.std(0) + 1e-9
    Zs = np.column_stack([np.ones(len(Z)), (Z - mu) / sd])
    y = fail.astype(float); w = np.zeros(Zs.shape[1])
    R = l2 * np.eye(Zs.shape[1]); R[0, 0] = 0
    for _ in range(50):
        p = 1 / (1 + np.exp(-Zs @ w))
        g = Zs.T @ (p - y) + R @ w
        Hs = Zs.T @ (Zs * (p * (1 - p))[:, None]) + R
        step = np.linalg.solve(Hs, g); w -= step
        if np.abs(step).max() < 1e-8:
            break
    def score(S2):
        Z2 = np.column_stack([np.log1p(np.maximum(S2[k], 0)) for k in keys])
        return np.column_stack([np.ones(len(Z2)), (Z2 - mu) / sd]) @ w
    return score, dict(zip(("intercept",) + tuple(keys), w))
