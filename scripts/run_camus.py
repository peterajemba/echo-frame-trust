"""CAMUS experiment (NOT RUN YET: waits on the data).
Usage: python3 -I scripts/run_camus.py CAMUS_ROOT_OR_NPZ_DIR OUTDIR [FOLD 0-4]
  (a folder of camus128_part*.npz from data_prep/prepare_camus.py also works)

Design (all splits by patient, never by frame):
  300 patients train the U-Net ensemble (5 members), 100 fit the score combiner,
  the remaining 100 are split 50/50 into calibration and test, repeated over 500 random splits.
  Failure: LV endocardium Dice < 0.80 OR Hausdorff > 10 mm (analysis choices; a sensitivity
  grid is reported). Poor-quality frames stay in: they are what the detector is for.
  Calibration variants:
    frame  : every calibration frame enters the pool (frames of one patient are dependent,
             so this is checked empirically, not covered by the theorem)
    patient: one randomly chosen frame per calibration patient (exchangeable, covered)
    weighted: frame variant with weights from the ImageQuality label mix (shift experiment:
             calibrate on Good+Medium-heavy patients, test on a Poor-heavy mix)
"""
import sys, json, time
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
import numpy as np, torch
from echotrust.camus import load, load_npz
from echotrust.model import train_unet, predict_proba
from echotrust.scores import base_scores, fit_combiner
from echotrust.metrics import frame_failure, roc_auc, aurc, tpr_at_far
from echotrust import conformal as cf

root, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
CFG = dict(size=128, members=5, epochs=30, n_train=300, n_comb=100, splits=500, alphas=(0.05, 0.10),
           beta=0.10, dice_min=0.80, hd_max_mm=10.0, sens_dice=(0.75, 0.80, 0.85), sens_hd=(8.0, 10.0, 12.0), seed=0)
torch.set_num_threads(4)
_npz = sorted(root.glob("camus128_part*.npz"))
D = load_npz(_npz) if _npz else load(root, CFG["size"])
pats = np.unique(D["patient"]); rng = np.random.default_rng(CFG["seed"]); rng.shuffle(pats)
tr, cb, ev = pats[:CFG["n_train"]], pats[CFG["n_train"]:CFG["n_train"] + CFG["n_comb"]], pats[CFG["n_train"] + CFG["n_comb"]:]
if len(sys.argv) > 3:   # five-fold rotation: fold f evaluates, fold f-1 fits the combiner, the rest train
    CFG["fold"] = f = int(sys.argv[3]); folds = np.array_split(pats, 5)
    ev, cb = folds[f], folds[(f - 1) % 5]
    tr = np.concatenate([folds[j] for j in range(5) if j not in (f, (f - 1) % 5)])
itr = np.isin(D["patient"], tr); irest = ~itr
print("frames", len(D["X"]), "train", int(itr.sum()), "rest", int(irest.sum()), flush=True)
probs = []
for k in range(CFG["members"]):
    t0 = time.time()
    wpath = out / f"member{k}.pt"
    if wpath.exists():   # resume: a member saved by an earlier, interrupted run
        from echotrust.model import UNet
        mdl = UNet(); mdl.load_state_dict(torch.load(wpath, weights_only=True)); mdl.eval()
        print(f"member {k} loaded from {wpath.name}", flush=True)
    else:
        mdl = train_unet(D["X"][itr], D["Y"][itr], seed=k, epochs=CFG["epochs"], log=lambda m: print(m, flush=True))
        torch.save(mdl.state_dict(), wpath)
    probs.append(predict_proba(mdl, D["X"][irest]))
    print(f"member {k} done in {time.time() - t0:.0f} s", flush=True)
S, lab = base_scores(probs)
Y, sp = D["Y"][irest], D["spacing_mm"][irest]
F = [frame_failure(lab[i], Y[i], tuple(sp[i]), CFG["dice_min"], CFG["hd_max_mm"]) for i in range(len(Y))]
fail = np.array([f[0] for f in F]); dsc = np.array([f[1] for f in F]); hd = np.array([f[2] for f in F])
P_ = D["patient"][irest]; Q_ = D["quality"][irest]
icb = np.isin(P_, cb); comb, coef = fit_combiner({k: v[icb] for k, v in S.items()}, fail[icb]); S["learned"] = comb(S)
np.savez_compressed(out / "scores.npz", dice=dsc, hd=hd, fail=fail, patient=P_, quality=Q_,
                    view=D["view"][irest], phase=D["phase"][irest], **{f"s_{k}": v for k, v in S.items()})
iev = np.isin(P_, ev); evp = np.unique(P_[iev])
res = {"config": CFG, "combiner": {k: float(v) for k, v in coef.items()}, "n_eval_frames": int(iev.sum()),
       "eval_fail_rate": float(fail[iev].mean()), "scores": {}}
for name, s in S.items():
    r = {"auroc": roc_auc(s[iev], fail[iev]), "aurc": aurc(s[iev], fail[iev].astype(float)),
         "tpr_at_far05_empirical": tpr_at_far(s[iev], fail[iev], 0.05)}
    for variant in ("frame", "patient"):
        for alpha in CFG["alphas"]:
            far, tpr, miss = [], [], []
            for k in range(CFG["splits"]):
                g = np.random.default_rng(1000 + k); pp = g.permutation(evp)
                cpat, tpat = pp[: len(pp) // 2], pp[len(pp) // 2:]
                ci = np.nonzero(np.isin(P_, cpat))[0]
                if variant == "patient":
                    ci = np.array([g.choice(np.nonzero(P_ == p)[0]) for p in cpat])
                ti = np.nonzero(np.isin(P_, tpat))[0]
                okc, flc = s[ci][~fail[ci]], s[ci][fail[ci]]
                if len(flc) < cf.min_pool_size(CFG["beta"]):
                    flc = np.concatenate([flc, [np.inf]])   # miss test cannot reject; documented
                dec, pok, _ = cf.three_way(s[ti], okc, flc, alpha, CFG["beta"])   # non-randomized
                ft = fail[ti]; rej = pok <= alpha
                far.append(rej[~ft].mean()); tpr.append(rej[ft].mean() if ft.any() else np.nan)
                miss.append(np.mean(dec[ft] == "trust") if ft.any() else np.nan)
            r[f"{variant}_alpha_{alpha}"] = dict(far_mean=float(np.mean(far)), far_q95=float(np.quantile(far, 0.95)),
                                                 tpr_mean=float(np.nanmean(tpr)), miss_mean=float(np.nanmean(miss)))
    res["scores"][name] = r
    print(name, json.dumps(r))
# sensitivity of the failure rate to the tolerance (counts only; detector results per cell are a TODO)
res["failure_rate_grid"] = {f"dice<{dm}|hd>{hm}": float(np.mean((dsc[iev] < dm) | (hd[iev] > hm)))
                            for dm in CFG["sens_dice"] for hm in CFG["sens_hd"]}
res["fail_rate_by_quality"] = {q: float(fail[iev & (Q_ == q)].mean()) for q in np.unique(Q_[iev])}
(out / "results.json").write_text(json.dumps(res, indent=2))
