"""Reduce CAMUS to small 128 x 128 files for the echotrust experiments.

Runs on your own computer. Needs Python 3.9+ and: pip install numpy scipy nibabel

CAMUS (Leclerc et al., IEEE TMI 38(9), 2019, doi 10.1109/TMI.2019.2900516) is licensed
CC BY-NC-SA 4.0, non-commercial scientific research only. Cite the paper for any use.

Two ways to run it:
  A) You already downloaded CAMUS (the NIfTI release, a folder or a .zip) from
     https://humanheart-project.creatis.insa-lyon.fr/database/#collection/6373703d73e9f0047faa1bc8
       python3 prepare_camus.py PATH_TO_FOLDER_OR_ZIP
  B) Let the script download it (about 3.8 GB) through the site's public API:
       python3 prepare_camus.py --download
     The API calls are written from Girder's public API documentation and have not been
     tried against this site. If they fail, use way A.

Output: camus128_partN.npz files in ./camus_out, each under 28 MB. Put them in data/camus.
Only the annotated end-diastole and end-systole frames are kept, resized to 128 x 128,
with their label maps, pixel spacing and the ImageQuality label. No age, sex or other
clinical fields are copied.
"""
import argparse, io, json, os, re, sys, tempfile, urllib.request, zipfile
from pathlib import Path

import numpy as np

SITE = "https://humanheart-project.creatis.insa-lyon.fr/api/v1"
COLLECTION = "6373703d73e9f0047faa1bc8"
SIZE = 128
LIMIT = 28 * 1024 * 1024


def api(path):
    with urllib.request.urlopen(SITE + path, timeout=120) as r:
        return json.loads(r.read().decode())


def download(dest: Path) -> Path:
    """Download every top-level folder of the CAMUS collection as zips into dest."""
    dest.mkdir(parents=True, exist_ok=True)
    folders = api(f"/folder?parentType=collection&parentId={COLLECTION}&limit=100")
    if not folders:
        sys.exit("The site listed no folders in the CAMUS collection. Please download it by hand (way A).")
    for f in folders:
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", f["name"])
        out = dest / f"{name}.zip"
        print(f"Downloading folder {f['name']} to {out} ...", flush=True)
        with urllib.request.urlopen(f"{SITE}/folder/{f['_id']}/download", timeout=600) as r, open(out, "wb") as fh:
            done = 0
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                fh.write(b); done += len(b)
                print(f"\r  {done / 2**20:,.0f} MB", end="", flush=True)
        print()
    return dest


def unpack(src: Path, work: Path) -> Path:
    """Unzip any .zip files under src (or src itself) into work; returns the folder to scan."""
    zips = [src] if src.suffix.lower() == ".zip" else sorted(src.rglob("*.zip"))
    if not zips:
        return src
    for z in zips:
        print(f"Unzipping {z} ...", flush=True)
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():
                p = (work / m.filename).resolve()
                if not str(p).startswith(str(work.resolve())):   # skip unsafe paths
                    continue
                if m.filename.endswith((".nii.gz", ".cfg")) or "/patient" in m.filename:
                    zf.extract(m, work)
    return work


def read_cfg(path: Path) -> dict:
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def resize(a, order):
    from scipy.ndimage import zoom
    return zoom(a, (SIZE / a.shape[0], SIZE / a.shape[1]), order=order)


def collect(root: Path):
    import nibabel as nib
    pdirs = sorted({p.parent for p in root.rglob("patient*_*CH_E?_gt.nii.gz")}, key=lambda p: p.name)
    if not pdirs:
        sys.exit(f"No CAMUS label files (patientXXXX_2CH_ED_gt.nii.gz and similar) found under {root}.")
    rec = {k: [] for k in ("X", "Y", "patient", "view", "phase", "quality", "spacing_mm", "native_shape")}
    for i, pdir in enumerate(pdirs):
        pid = pdir.name
        for v in ("2CH", "4CH"):
            cfg = pdir / f"Info_{v}.cfg"
            q = read_cfg(cfg).get("ImageQuality", "NA") if cfg.exists() else "NA"
            for ph in ("ED", "ES"):
                fi, fg = pdir / f"{pid}_{v}_{ph}.nii.gz", pdir / f"{pid}_{v}_{ph}_gt.nii.gz"
                if not (fi.exists() and fg.exists()):
                    continue
                ni, ng = nib.load(str(fi)), nib.load(str(fg))
                img = np.squeeze(np.asarray(ni.dataobj, dtype=np.float32))
                gt = np.squeeze(np.asarray(ng.dataobj)).astype(np.int16)
                if img.ndim != 2 or img.shape != gt.shape:
                    print(f"  skipped {fi.name}: shape {img.shape} vs {gt.shape}")
                    continue
                sp = np.array(ni.header.get_zooms()[:2], float)
                lo, hi = float(img.min()), float(img.max())
                x = np.clip(np.round(255 * (resize(img, 1) - lo) / max(hi - lo, 1e-6)), 0, 255).astype(np.uint8)
                y = resize(gt, 0).astype(np.uint8)
                for k, val in zip(rec, (x, y, pid, v, ph, q, sp, np.array(img.shape))):
                    rec[k].append(val)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1} of {len(pdirs)} patients read", flush=True)
    return {k: np.stack(val) if k in ("X", "Y", "spacing_mm", "native_shape") else np.array(val)
            for k, val in rec.items()}


def save_parts(D, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    pats = np.unique(D["patient"])
    chunks = [pats]
    while True:
        files = []
        for n, ch in enumerate(chunks, 1):
            m = np.isin(D["patient"], ch)
            f = out / f"camus128_part{n}.npz"
            np.savez_compressed(f, **{k: val[m] for k, val in D.items()})
            files.append(f)
        if all(f.stat().st_size < LIMIT for f in files):
            return files
        for f in files:
            f.unlink()
        chunks = [c for ch in chunks for c in np.array_split(ch, 2)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="CAMUS folder or .zip you downloaded")
    ap.add_argument("--download", action="store_true", help="download CAMUS from the site first")
    ap.add_argument("--out", default="camus_out", help="output folder (default camus_out)")
    a = ap.parse_args()
    if not a.source and not a.download:
        ap.error("give the CAMUS folder or .zip, or --download")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = download(Path(a.out) / "download") if a.download else Path(a.source).expanduser()
        root = unpack(src, tmp / "unzipped")
        D = collect(root)
        files = save_parts(D, Path(a.out))
    q = {str(k): int(v) for k, v in zip(*np.unique(D["quality"], return_counts=True))}
    print(f"\nDone: {len(np.unique(D['patient']))} patients, {len(D['X'])} frames, quality labels {q}.")
    print("Files written (copy them to data/camus):")
    for f in files:
        print(f"  {f}  ({f.stat().st_size / 2**20:.1f} MB)")
    if a.download:
        print(f"The full download stays in {Path(a.out) / 'download'}; you can delete it once the files are copied.")


if __name__ == "__main__":
    main()
