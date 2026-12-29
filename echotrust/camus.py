"""Loader for the public CAMUS dataset (Leclerc et al., IEEE TMI 2019, doi 10.1109/TMI.2019.2900516),
NIfTI release. Licence CC BY-NC-SA 4.0, non-commercial scientific research only; cite the paper.

UNCHECKED: the file layout below is taken from public descriptions of the NIfTI release and
has not been run against the real files yet. Expected layout:
  <root>/patientXXXX/patientXXXX_{2CH,4CH}_{ED,ES}.nii.gz      image
  <root>/patientXXXX/patientXXXX_{2CH,4CH}_{ED,ES}_gt.nii.gz   labels 0 bg, 1 LV endo, 2 myocardium, 3 LA
  <root>/patientXXXX/Info_{2CH,4CH}.cfg                        key: value lines incl. ImageQuality
"""
from __future__ import annotations
from pathlib import Path
import numpy as np


def read_cfg(path: Path) -> dict:
    out = {}
    for line in Path(path).read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1); out[k.strip()] = v.strip()
    return out


def _resize(a, shape, order):
    from scipy.ndimage import zoom
    f = (shape[0] / a.shape[0], shape[1] / a.shape[1])
    return zoom(a, f, order=order)


def load(root, size=128, views=("2CH", "4CH"), phases=("ED", "ES")):
    """Returns dict of arrays: X (N,size,size) float, Y (N,size,size) int, patient, view, phase,
    quality ('Good'/'Medium'/'Poor'), spacing_mm (N,2) after resizing, plus the native-size
    reference for metric computation is NOT kept (metrics are computed at the working size,
    scaled by spacing; a native-resolution check is a TODO)."""
    import nibabel as nib
    root = Path(root)
    rec = {k: [] for k in ("X", "Y", "patient", "view", "phase", "quality", "spacing_mm")}
    for pdir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("patient")):
        pid = pdir.name
        for v in views:
            cfg = pdir / f"Info_{v}.cfg"
            q = read_cfg(cfg).get("ImageQuality", "NA") if cfg.exists() else "NA"
            for ph in phases:
                fi, fg = pdir / f"{pid}_{v}_{ph}.nii.gz", pdir / f"{pid}_{v}_{ph}_gt.nii.gz"
                if not (fi.exists() and fg.exists()):
                    continue
                ni, ng = nib.load(str(fi)), nib.load(str(fg))
                img = np.squeeze(np.asarray(ni.dataobj, dtype=np.float32))
                gt = np.squeeze(np.asarray(ng.dataobj)).astype(np.int64)
                sp = np.array(ni.header.get_zooms()[:2], float)
                img, gt, sp = img.T, gt.T, sp[::-1]   # arrays are (lateral, depth): put depth on axis 0 (checked Dec 25)
                sp_new = sp * np.array(img.shape) / size
                img = _resize(img, (size, size), 1); gt = _resize(gt, (size, size), 0)
                img = (img - img.min()) / max(img.max() - img.min(), 1e-6)
                for k, val in zip(rec, (img, gt, pid, v, ph, q, sp_new)):
                    rec[k].append(val)
    return {k: np.stack(v) if k in ("X", "Y", "spacing_mm") else np.array(v) for k, v in rec.items()}


def load_npz(paths):
    """Load the camus128_partN.npz files made by data_prep/prepare_camus.py.
    Returns the same dict as load(): X float in [0,1], Y int64, spacing_mm after resizing."""
    parts = [np.load(str(p)) for p in sorted(paths)]
    D = {k: np.concatenate([q[k] for q in parts]) for k in parts[0].files}
    X, Y = D["X"].astype(np.float32) / 255.0, D["Y"].astype(np.int64)
    sp = D["spacing_mm"].astype(float) * D["native_shape"] / X.shape[1]
    # Checked Dec 25, 2026 on the real files: the NIfTI arrays are stored (lateral, depth) for every
    # frame, so all frames are transposed to put depth (apex at top) on axis 0.
    X = np.ascontiguousarray(np.transpose(X, (0, 2, 1))); Y = np.ascontiguousarray(np.transpose(Y, (0, 2, 1)))
    sp = sp[:, ::-1].copy()
    return {"X": X, "Y": Y, "patient": D["patient"], "view": D["view"], "phase": D["phase"],
            "quality": D["quality"], "spacing_mm": sp}
