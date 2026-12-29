"""Trust / review / reject shares on CAMUS (frame variant, non-randomized p-values), and how
often the calibration half holds enough failures for the miss test to act.
Usage: python3 -I scripts/camus_decisions.py CAMUS_RESULTS_DIR CAMUS_NPZ_DIR"""
import sys, json, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from echotrust import conformal as cf
res = Path(sys.argv[1]); Z = np.load(res / "scores.npz"); cfg = json.loads((res / "results.json").read_text())["config"]
all500 = np.array(sorted(set(np.load(sorted(glob.glob(str(Path(sys.argv[2]) / "camus128_part*.npz")))[0])["patient"])))
g0 = np.random.default_rng(cfg["seed"]); pp = all500.copy(); g0.shuffle(pp); ev = pp[cfg["n_train"] + cfg["n_comb"]:]
P_, fail = Z["patient"], Z["fail"].astype(bool); iev = np.isin(P_, ev); evp = np.unique(P_[iev])
out = {"n_eval_frames": int(iev.sum()), "n_eval_failures": int(fail[iev].sum())}
for name in [k[2:] for k in Z.files if k.startswith("s_")]:
    s = Z["s_" + name]; r = {}
    for alpha in cfg["alphas"]:
        sh, active, nf = [], [], []
        for k in range(cfg["splits"]):
            g = np.random.default_rng(1000 + k); p = g.permutation(evp)
            ci = np.nonzero(np.isin(P_, p[: len(p) // 2]))[0]; ti = np.nonzero(np.isin(P_, p[len(p) // 2:]))[0]
            okc, flc = s[ci][~fail[ci]], s[ci][fail[ci]]; nf.append(len(flc))
            act = len(flc) >= cf.min_pool_size(cfg["beta"]); active.append(act)
            if not act:
                flc = np.concatenate([flc, [np.inf]])
            dec, _, _ = cf.three_way(s[ti], okc, flc, alpha, cfg["beta"])
            sh.append([np.mean(dec == "trust"), np.mean((dec == "review") | (dec == "empty")), np.mean(dec == "reject")])
        r[f"alpha_{alpha}"] = dict(trust_review_reject=np.mean(sh, 0).round(3).tolist(),
                                   miss_test_active_share=float(np.mean(active)), cal_failures_median=float(np.median(nf)))
    out[name] = r; print(name, json.dumps(r))
(res / "decisions.json").write_text(json.dumps(out, indent=2))
