"""Full-size check: recompute each frame's Dice, Hausdorff and failure label at the native image size.
Usage: python3 -I scripts/camus_native.py CV_DIR NPZ_DIR NATIVE_GT_NPZ OUTDIR
For each fold, the saved ensemble members predict the evaluation frames at 128 x 128; the ensemble-mean
class probabilities are transposed back to the NIfTI orientation, resized to the frame's native size
(linear interpolation) and labelled by argmax, then compared with the native reference from
data_prep/prepare_camus_native_gt.py using its pixel spacing. Writes OUTDIR/fold{f}/scores.npz (the fold's
scores.npz with dice, hd and fail replaced by the native values), so camus_cv.py can pool it, and
OUTDIR/native_summary.json."""
import sys, json, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from scipy.ndimage import zoom
from echotrust.camus import load_npz
from echotrust.model import UNet, predict_proba
from echotrust.metrics import frame_failure

cv, npzdir, gtp, out = map(Path, sys.argv[1:5]); out.mkdir(parents=True, exist_ok=True)
parts = sorted(glob.glob(str(npzdir / "camus128_part*.npz")))
D = load_npz(parts)
raw = [np.load(p) for p in parts]; nshape = np.concatenate([r["native_shape"] for r in raw])
G = np.load(gtp)
all500 = np.array(sorted(set(D["patient"]))); g0 = np.random.default_rng(0); pats = all500.copy(); g0.shuffle(pats)
folds = np.array_split(pats, 5)
torch.set_num_threads(4)
summ = {"per_fold": {}}; allrows = []
for f in range(5):
    Z = dict(np.load(cv / f"fold{f}" / "scores.npz"))
    fd = cv / f"fold{f}"
    irest = np.nonzero(~np.isin(D["patient"], np.concatenate([folds[j] for j in range(5) if j not in (f, (f - 1) % 5)])))[0]
    assert len(irest) == len(Z["patient"]) and np.all(D["patient"][irest] == Z["patient"]), f
    members = []
    for k in range(5):
        m = UNet(); m.load_state_dict(torch.load(fd / f"member{k}.pt", weights_only=True)); m.eval(); members.append(m)
    dn, hn, fn = Z["dice"].copy(), Z["hd"].copy(), Z["fail"].copy(); nf = 0
    for s in range(0, len(irest), 64):
        idx = irest[s:s + 64]
        P = np.mean([predict_proba(m, D["X"][idx]) for m in members], 0)          # (n, C, 128, 128), transposed
        for j, i in enumerate(idx):
            key = f"{D['patient'][i]}_{D['view'][i]}_{D['phase'][i]}"
            ref = G["gt_" + key]; sp = tuple(G["sp_" + key])
            assert ref.shape == tuple(nshape[i]), (key, ref.shape, nshape[i])
            Pn = np.stack([zoom(c.T, (ref.shape[0] / 128, ref.shape[1] / 128), order=1) for c in P[j]])
            lab = Pn.argmax(0)
            fl, d, h = frame_failure(lab, ref, sp, 0.80, 10.0)
            r = s + j; dn[r], hn[r], fn[r] = d, h, fl; nf += 1
    iev = np.isin(Z["patient"], folds[f])
    allrows.append((Z["fail"][iev].astype(bool), fn[iev].astype(bool), dn[iev], hn[iev], Z["dice"][iev], Z["hd"][iev]))
    (out / f"fold{f}").mkdir(exist_ok=True)
    Z.update(dice=dn, hd=hn, fail=fn); np.savez_compressed(out / f"fold{f}" / "scores.npz", **Z)
    summ["per_fold"][f] = {"frames": nf, "eval_failures_128": int(Z["fail"][iev].sum()) if False else int(allrows[-1][0].sum()),
                           "eval_failures_native": int(allrows[-1][1].sum())}
    print("fold", f, summ["per_fold"][f], flush=True)
f128, fnat, dnat, hnat, d128, h128 = (np.concatenate(c) for c in zip(*allrows))
summ.update(n_frames=int(len(fnat)), failures_128=int(f128.sum()), failures_native=int(fnat.sum()),
            fail_to_ok=int((f128 & ~fnat).sum()), ok_to_fail=int((~f128 & fnat).sum()),
            dice_median_128=float(np.median(d128)), dice_median_native=float(np.median(dnat)),
            hd_median_128=float(np.nanmedian(h128)), hd_median_native=float(np.nanmedian(hnat)))
(out / "native_summary.json").write_text(json.dumps(summ, indent=2)); print(json.dumps(summ, indent=2))
