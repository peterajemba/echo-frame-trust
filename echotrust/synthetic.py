"""Synthetic apical-view frames for testing the pipeline end to end before CAMUS is in hand.
These are cartoons (ellipses, a sector, Rayleigh speckle, a few artifact types); results on
them check the code and the guarantee, and say nothing about real echocardiography."""
from __future__ import annotations
import numpy as np

ARTIFACTS = ("none", "shadow", "dropout", "low_contrast", "clutter", "off_sector")


def _ellipse(yy, xx, cy, cx, ry, rx, ang=0.0):
    c, s = np.cos(ang), np.sin(ang)
    y, x = yy - cy, xx - cx
    u, v = c * y + s * x, -s * y + c * x
    return (u / ry) ** 2 + (v / rx) ** 2 <= 1.0


def frame(rng: np.random.Generator, size=128, artifact="none", severity=0.0):
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    apex = (4.0, size / 2)
    r = np.hypot(yy - apex[0], xx - apex[1]); th = np.arctan2(xx - apex[1], yy - apex[0])
    sector = (r < size * 0.95) & (np.abs(th) < np.deg2rad(40))
    shift = rng.normal(0, 2, 2)
    if artifact == "off_sector":
        shift[1] += np.sign(rng.normal()) * (14 + 18 * severity)
    cy, cx = size * 0.43 + shift[0], size / 2 + shift[1]
    ry, rx = rng.uniform(0.24, 0.30) * size, rng.uniform(0.11, 0.15) * size
    ang = rng.normal(0, 0.08)
    lv = _ellipse(yy, xx, cy, cx, ry, rx, ang)
    t = rng.uniform(0.04, 0.06) * size
    epi = _ellipse(yy, xx, cy - t * 0.3, cx, ry + t, rx + t, ang)
    mitral = cy + ry * 0.75
    lab = np.zeros((size, size), np.int64)
    myo = epi & ~lv & (yy < mitral)
    la = _ellipse(yy, xx, mitral + 0.12 * size, cx, 0.11 * size, 0.10 * size) & ~epi
    lv = lv & (yy < mitral + 2)
    lab[myo] = 2; lab[lv] = 1; lab[la] = 3
    lab[~sector] = 0
    img = np.full((size, size), rng.uniform(0.25, 0.4))
    img[myo] = rng.uniform(0.55, 0.75); img[lv | la] = rng.uniform(0.05, 0.12)
    contrast, noise = 1.0, 1.0
    if artifact == "low_contrast":
        contrast, noise = 1 - 0.75 * severity, 1 + 1.5 * severity
    img = img.mean() + contrast * (img - img.mean())
    if artifact == "dropout":           # lose a stretch of the lateral wall
        side = np.sign(rng.normal()) or 1.0
        seg = myo & (np.sign(xx - cx) == side) & (np.abs(yy - cy) < ry * (0.3 + 0.6 * severity))
        img[seg] = img[lv].mean() if lv.any() else 0.1
    if artifact == "clutter":           # near-field haze over the apex and cavity
        haze = np.exp(-((yy - (cy - ry * 0.4)) / (0.25 * size)) ** 2) * (0.3 + 0.5 * severity)
        img = img + haze * (lv | myo)
    speckle = rng.rayleigh(np.sqrt(2 / np.pi), (size, size)) ** noise
    img = img * speckle
    if artifact == "shadow":            # rib shadow: a dark wedge
        a0 = rng.uniform(-0.5, 0.5); w = 0.10 + 0.25 * severity
        img[(np.abs(th - a0) < w) & (r > size * 0.15)] *= 0.08
    img = img * (0.6 + 0.4 * np.clip(1 - r / size, 0, 1))   # depth attenuation
    img[~sector] = 0.0
    img = np.clip(img / np.percentile(img[sector], 99.5), 0, 1)
    return img.astype(np.float32), lab


def dataset(n, rng, p_artifact=0.3, severity=(0.2, 1.0), artifacts=ARTIFACTS[1:]):
    X, Y, A, S = [], [], [], []
    for _ in range(n):
        if rng.random() < p_artifact:
            a = artifacts[rng.integers(len(artifacts))]; s = rng.uniform(*severity)
        else:
            a, s = "none", 0.0
        x, y = frame(rng, artifact=a, severity=s)
        X.append(x); Y.append(y); A.append(a); S.append(s)
    return np.stack(X), np.stack(Y), np.array(A), np.array(S)
