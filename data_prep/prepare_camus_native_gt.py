"""Native-size CAMUS label maps for the full-resolution check.

Runs on your own computer, on the same CAMUS folder you used for prepare_camus.py:
    python3 prepare_camus_native_gt.py ~/Downloads/CAMUS_database_nifti
Needs numpy and nibabel (already installed for prepare_camus.py).

Output: camus_native_gt.npz in ./camus_out (a few MB), holding only the reference label maps
(end-diastole and end-systole, both views) at their original size, with pixel spacing.
No images and no clinical fields. CAMUS: CC BY-NC-SA 4.0, non-commercial research only;
cite Leclerc et al., IEEE TMI 38(9), 2019.
"""
import argparse, sys
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="CAMUS NIfTI folder")
    ap.add_argument("--out", default="camus_out")
    a = ap.parse_args()
    import nibabel as nib
    root = Path(a.source).expanduser()
    files = sorted(root.rglob("patient*_*CH_E?_gt.nii.gz"))
    if not files:
        sys.exit(f"No CAMUS label files found under {root}.")
    out = {}
    for i, f in enumerate(files):
        key = f.name.replace("_gt.nii.gz", "")            # patient0001_2CH_ED
        n = nib.load(str(f))
        out["gt_" + key] = np.squeeze(np.asarray(n.dataobj)).astype(np.uint8)
        out["sp_" + key] = np.array(n.header.get_zooms()[:2], float)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1} of {len(files)} label maps read", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    dest = Path(a.out) / "camus_native_gt.npz"
    np.savez_compressed(dest, **out)
    print(f"Done: {len(files)} label maps. Wrote:\n  {dest}  ({dest.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
