"""Recompute the split-level results from a saved scores.npz (non-randomized p-values, so no
decision depends on a coin flip; the bounds then hold as inequalities).
Usage: python3 -I scripts/analyze_scores.py RUNDIR [n_cal] [splits]"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from echotrust import conformal as cf
from echotrust.metrics import roc_auc, aurc, tpr_at_far

run = Path(sys.argv[1]); n_cal = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
R = int(sys.argv[3]) if len(sys.argv) > 3 else 500
z = np.load(run / "scores.npz", allow_pickle=True)
rest, fail = z["rest"], z["fail"]
names = [k[2:] for k in z.files if k.startswith("s_")]
res = {"n_rest": int(len(rest)), "n_fail_rest": int(fail[rest].sum()), "n_cal": n_cal, "splits": R, "scores": {}}
for nm in names:
    s = z["s_" + nm][rest]; f = fail[rest]
    r = {"auroc": roc_auc(s, f), "aurc": aurc(s, f.astype(float)), "tpr_at_far05_empirical": tpr_at_far(s, f, 0.05)}
    for alpha, beta in ((0.05, 0.10), (0.10, 0.10)):
        acc = {k: [] for k in ("far", "tpr", "miss", "trust", "review", "reject", "empty", "n_fail_cal")}
        for k in range(R):
            g = np.random.default_rng(10_000 + k); p = g.permutation(len(s))
            ci, ti = p[:n_cal], p[n_cal:]
            dec, pok, _ = cf.three_way(s[ti], s[ci][~f[ci]], s[ci][f[ci]], alpha, beta)
            ft = f[ti]; rej = pok <= alpha
            acc["far"].append(rej[~ft].mean()); acc["tpr"].append(rej[ft].mean() if ft.any() else np.nan)
            acc["miss"].append(np.mean(dec[ft] == "trust") if ft.any() else np.nan)
            for x in ("trust", "review", "reject", "empty"): acc[x].append(np.mean(dec == x))
            acc["n_fail_cal"].append(f[ci].sum())
        r[f"a{alpha}_b{beta}"] = {
            "far_mean": float(np.mean(acc["far"])), "far_q95": float(np.quantile(acc["far"], 0.95)),
            "reject_fail_mean": float(np.nanmean(acc["tpr"])), "trust_fail_mean": float(np.nanmean(acc["miss"])),
            **{f"share_{x}": float(np.mean(acc[x])) for x in ("trust", "review", "reject", "empty")},
            "n_fail_cal_mean": float(np.mean(acc["n_fail_cal"]))}
    res["scores"][nm] = r
(run / "results_nonrandom.json").write_text(json.dumps(res, indent=2))
print(json.dumps({"n_rest": res["n_rest"], "n_fail_rest": res["n_fail_rest"]}))
for nm, r in res["scores"].items():
    a = r["a0.05_b0.1"]; b = r["a0.1_b0.1"]
    print(f"{nm:9s} AUROC {r['auroc']:.3f} AURC {r['aurc']:.4f} | a.05: FAR {a['far_mean']:.3f} (q95 {a['far_q95']:.3f}) rejF {a['reject_fail_mean']:.3f} trustF {a['trust_fail_mean']:.3f} trust/review/reject {a['share_trust']:.3f}/{a['share_review']:.3f}/{a['share_reject']:.3f} | a.10: FAR {b['far_mean']:.3f} rejF {b['reject_fail_mean']:.3f}")
