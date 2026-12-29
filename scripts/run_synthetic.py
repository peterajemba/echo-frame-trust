"""End-to-end check on synthetic frames: train a small U-Net ensemble, score a held-out pool,
and test the conformal false-alarm and miss bounds over many random calibration/test splits.
Usage: python3 -I scripts/run_synthetic.py OUTDIR ['{"epochs": 6, ...}']  (JSON overrides CFG)"""
import sys, json, time
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
import numpy as np, torch
from echotrust.synthetic import dataset
from echotrust.model import train_unet, predict_proba
from echotrust.scores import base_scores, fit_combiner
from echotrust.metrics import dice, roc_auc, aurc, tpr_at_far
from echotrust import conformal as cf

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
CFG = dict(n_train=800, train_p_art=0.15, train_sev=(0.1, 0.5), n_pool=3000, pool_p_art=0.35,
           pool_sev=(0.2, 1.0), members=5, epochs=20, dice_min=0.85, n_comb=1000, n_cal=1000,
           splits=500, alphas=(0.05, 0.10), beta=0.10, seed=0)
if len(sys.argv) > 2:                      # JSON overrides, e.g. '{"epochs": 6}'
    CFG.update({k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(sys.argv[2]).items()})
log = open(out / "log.txt", "w")
def say(s): print(s); log.write(s + "\n"); log.flush()

rng = np.random.default_rng(CFG["seed"])
Xtr, Ytr, _, _ = dataset(CFG["n_train"], rng, CFG["train_p_art"], CFG["train_sev"])
Xp, Yp, Ap, Sp = dataset(CFG["n_pool"], rng, CFG["pool_p_art"], CFG["pool_sev"])
t0 = time.time(); probs = []
for k in range(CFG["members"]):
    m = train_unet(Xtr, Ytr, seed=k, epochs=CFG["epochs"])
    torch.save(m.state_dict(), out / f"member{k}.pt")
    probs.append(predict_proba(m, Xp)); say(f"member {k} done {time.time() - t0:.0f}s")
S, lab = base_scores(probs)
d = np.array([dice(lab[i] == 1, Yp[i] == 1) for i in range(len(Yp))])
fail = d < CFG["dice_min"]
say(f"pool frames {len(d)}, failures {fail.sum()} ({fail.mean():.3f}); median LV Dice {np.median(d):.3f}")
for a in np.unique(Ap):
    say(f"  artifact {a:13s} n={np.sum(Ap == a):4d} fail rate {fail[Ap == a].mean():.3f}")

idx = rng.permutation(len(d)); comb_i, rest = idx[:CFG["n_comb"]], idx[CFG["n_comb"]:]
comb, coef = fit_combiner({k: v[comb_i] for k, v in S.items()}, fail[comb_i])
S["learned"] = comb(S)
say("combiner weights " + json.dumps({k: round(float(v), 3) for k, v in coef.items()}))
np.savez_compressed(out / "scores.npz", dice=d, fail=fail, artifact=Ap, severity=Sp, rest=rest,
                    **{f"s_{k}": v for k, v in S.items()})

res = {"config": CFG, "n_fail_rest": int(fail[rest].sum()), "n_rest": int(len(rest)), "scores": {}}
for name, s in S.items():
    sr, fr = s[rest], fail[rest]
    r = {"auroc": roc_auc(sr, fr), "aurc_loss_fail": aurc(sr, fr.astype(float)),
         "tpr_at_far05_empirical": tpr_at_far(sr, fr, 0.05)}
    for alpha in CFG["alphas"]:
        fars, tprs, miss, tw = [], [], [], {x: [] for x in ("trust", "review", "reject", "empty")}
        for sp in range(CFG["splits"]):
            g = np.random.default_rng(10_000 + sp)
            p = g.permutation(len(rest)); ci, ti = p[:CFG["n_cal"]], p[CFG["n_cal"]:]
            okc, flc = sr[ci][~fr[ci]], sr[ci][fr[ci]]
            dec, pok, pfl = cf.three_way(sr[ti], okc, flc, alpha, CFG["beta"])   # non-randomized: no coin-flip decisions
            rej = pok <= alpha; ft = fr[ti]
            fars.append(rej[~ft].mean()); tprs.append(rej[ft].mean())
            miss.append(np.mean(dec[ft] == "trust"))
            for x in tw: tw[x].append(np.mean(dec == x))
        r[f"alpha_{alpha}"] = {
            "far_mean": float(np.mean(fars)), "far_q95": float(np.quantile(fars, 0.95)),
            "tpr_mean": float(np.mean(tprs)), "miss_trusted_mean_beta": float(np.mean(miss)),
            **{f"frac_{x}": float(np.mean(v)) for x, v in tw.items()}}
    res["scores"][name] = r
    say(f"{name:9s} AUROC {r['auroc']:.3f}  " + "  ".join(
        f"a={a}: FAR {r[f'alpha_{a}']['far_mean']:.3f} TPR {r[f'alpha_{a}']['tpr_mean']:.3f}" for a in CFG["alphas"]))
(out / "results.json").write_text(json.dumps(res, indent=2))
say(f"done {time.time() - t0:.0f}s")
