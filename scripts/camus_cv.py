"""Pool the five-fold CAMUS rotation (each patient evaluated once, by models that never saw it).
Usage: python3 -I scripts/camus_cv.py CV_DIR CAMUS_NPZ_DIR
CV_DIR holds fold0..fold4, each written by run_camus.py with that fold number.
Calibration and test always come from the same fold (same models). Per fold: 500 random
50/50 patient splits, as in run_camus.py. Pooled rates: false-alarm rate = mean over all
fold-splits; failures rejected / trusted = total over fold-splits of failed test frames
rejected / trusted, divided by total failed test frames; also per-fold means.
Also: the quality-mix shift check of camus_shift.py, per fold, pooled."""
import sys, json, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from echotrust import conformal as cf
from echotrust.metrics import roc_auc, aurc

cv, npzdir = Path(sys.argv[1]), Path(sys.argv[2])
all500 = np.array(sorted(set(np.load(sorted(glob.glob(str(npzdir / "camus128_part*.npz")))[0])["patient"])))
g0 = np.random.default_rng(0); pats = all500.copy(); g0.shuffle(pats); folds = np.array_split(pats, 5)
CL = ["Good", "Medium", "Poor"]; keep_cal = {"Good": 1.0, "Medium": 1.0, "Poor": 0.25}; keep_test = {"Good": 0.25, "Medium": 1.0, "Poor": 1.0}
alphas, beta, S = (0.05, 0.10), 0.10, 500
names = ["msp", "entropy", "ens_dice", "shape", "learned"]
acc = {n: {a: dict(far=[], rej=0, trust=0, nfail=0, far_pat=[], dec=[], active=[], sh_u=[], sh_w=[], sh_e=[], bnd=[]) for a in alphas} for n in names}
pooled = dict(fail=[], quality=[], dice=[], hd=[], **{n: [] for n in names}); auroc_fold = {n: [] for n in names}
for f in range(5):
    Z = np.load(cv / f"fold{f}" / "scores.npz"); P_, Q_, fail = Z["patient"], Z["quality"], Z["fail"].astype(bool)
    iev = np.isin(P_, folds[f]); evp = np.unique(P_[iev])
    assert len(evp) == 100, (f, len(evp))
    pooled["fail"].append(fail[iev]); pooled["quality"].append(Q_[iev]); pooled["dice"].append(Z["dice"][iev]); pooled["hd"].append(Z["hd"][iev])
    for n in names:
        s = Z["s_" + n]; pooled[n].append(s[iev]); auroc_fold[n].append(roc_auc(s[iev], fail[iev]))
        for a in alphas:
            A = acc[n][a]
            for k in range(S):
                g = np.random.default_rng(1000 + k); p = g.permutation(evp)
                cpat, tpat = p[: len(p) // 2], p[len(p) // 2:]
                ci = np.nonzero(np.isin(P_, cpat))[0]; ti = np.nonzero(np.isin(P_, tpat))[0]
                okc, flc = s[ci][~fail[ci]], s[ci][fail[ci]]
                act = len(flc) >= cf.min_pool_size(beta); A["active"].append(act)
                if not act:
                    flc = np.concatenate([flc, [np.inf]])
                dec, pok, _ = cf.three_way(s[ti], okc, flc, a, beta); ft = fail[ti]; rej = pok <= a
                A["far"].append(rej[~ft].mean()); A["rej"] += int(rej[ft].sum()); A["trust"] += int((dec[ft] == "trust").sum()); A["nfail"] += int(ft.sum())
                A["dec"].append([np.mean(dec == "trust"), np.mean((dec == "review") | (dec == "empty")), np.mean(dec == "reject")])
                # one frame per calibration patient (Theorem 1 exactly)
                cp1 = np.array([g.choice(np.nonzero(P_ == q)[0]) for q in cpat]); okp = s[cp1][~fail[cp1]]
                A["far_pat"].append((cf.pvalues_upper(okp, s[ti][~ft]) <= a).mean())
                # quality-mix shift
                u = g.random(len(s)); kc = np.array([keep_cal[q] for q in Q_]); kt = np.array([keep_test[q] for q in Q_])
                cs = np.nonzero(np.isin(P_, cpat) & ~fail & (u < kc))[0]; ts = np.nonzero(np.isin(P_, tpat) & ~fail & (u < kt))[0]
                pi = np.array([np.mean(Q_[cs] == c) for c in CL]); rho = np.array([np.mean(Q_[ts] == c) for c in CL])
                if np.any(pi == 0) or len(ts) == 0:
                    continue
                call = np.nonzero(np.isin(P_, cpat) & (u < kc))[0]; tall = np.nonzero(np.isin(P_, tpat) & (u < kt))[0]
                qo = np.array([np.mean(Q_[tall] == c) for c in CL])
                ac = np.array([np.mean(~fail[call][Q_[call] == c]) if np.any(Q_[call] == c) else 1.0 for c in CL]); rh = qo * ac; rh /= rh.sum()
                ix = {c: j for j, c in enumerate(CL)}; cidx = np.array([ix[q] for q in Q_[cs]]); tidx = np.array([ix[q] for q in Q_[ts]])
                A["sh_u"].append((cf.pvalues_upper(s[cs], s[ts]) <= a).mean())
                w = rho / pi; A["sh_w"].append((cf.weighted_pvalues_upper(s[cs], w[cidx], s[ts], w[tidx]) <= a).mean())
                w = rh / pi; A["sh_e"].append((cf.weighted_pvalues_upper(s[cs], w[cidx], s[ts], w[tidx]) <= a).mean())
                A["bnd"].append(a + 0.5 * np.abs(rho - pi).sum())
    print("fold", f, "done", flush=True)
fail = np.concatenate(pooled["fail"]); Q = np.concatenate(pooled["quality"])
out = {"n_frames": int(len(fail)), "n_failures": int(fail.sum()),
       "dice_median": float(np.median(np.concatenate(pooled["dice"]))), "hd_median_mm": float(np.nanmedian(np.concatenate(pooled["hd"]))),
       "fail_by_quality": {c: [int(fail[Q == c].sum()), int((Q == c).sum())] for c in CL}, "scores": {}}
for n in names:
    s = np.concatenate(pooled[n]); r = {"auroc_pooled": roc_auc(s, fail), "aurc_pooled": aurc(s, fail.astype(float)),
                                       "auroc_fold_mean": float(np.mean(auroc_fold[n])), "auroc_fold_range": [float(min(auroc_fold[n])), float(max(auroc_fold[n]))]}
    for a in alphas:
        A = acc[n][a]
        r[f"alpha_{a}"] = dict(far_mean=float(np.mean(A["far"])), far_q95=float(np.quantile(A["far"], 0.95)),
                               far_patient_mean=float(np.mean(A["far_pat"])), far_patient_q95=float(np.quantile(A["far_pat"], 0.95)),
                               failures_rejected=A["rej"] / A["nfail"], failures_trusted=A["trust"] / A["nfail"],
                               trust_review_reject=np.mean(A["dec"], 0).round(3).tolist(), miss_test_active=float(np.mean(A["active"])),
                               shift_unweighted=float(np.mean(A["sh_u"])), shift_weighted_true=float(np.mean(A["sh_w"])),
                               shift_weighted_est=float(np.mean(A["sh_e"])), shift_bound=float(np.mean(A["bnd"])), shift_splits=len(A["sh_u"]))
    out["scores"][n] = r; print(n, json.dumps(r))
(cv / "cv_results.json").write_text(json.dumps(out, indent=2)); print(json.dumps({k: v for k, v in out.items() if k != "scores"}))
