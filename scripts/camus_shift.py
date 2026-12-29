"""CAMUS quality-mix shift check (Proposition 3), from the scores saved by run_camus.py.
Usage: python3 -I scripts/camus_shift.py CAMUS_RESULTS_DIR CAMUS_NPZ_DIR

Uses only the 100 evaluation patients (the combiner patients are left out, because the
learned score was fitted on them). Per split: patients are split 50/50 at random; the
calibration pool keeps acceptable frames with probabilities Good 1, Medium 1, Poor 0.25
(a mix poor in Poor), the test pool keeps acceptable frames with Good 0.25, Medium 1, Poor 1
(rich in Poor). Reported: unweighted false-alarm rate, the Proposition 3 bound
alpha + half the L1 distance between the mixes, and the weighted rule with weights
rho_c / pi_c, where rho is either the true acceptable-frame mix of the test pool (oracle)
or estimated as q_c P(ok | c) from the observed test mix q and calibration acceptance rates.
All frames of a calibration patient are pooled (frame variant)."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from echotrust import conformal as cf

res = Path(sys.argv[1])
Z = np.load(res / "scores.npz", allow_pickle=False)
cfg = json.loads((res / "results.json").read_text())["config"]
P_, Q_, fail = Z["patient"], Z["quality"], Z["fail"].astype(bool)
pats = np.unique(P_)              # the 200 non-training patients, same order as run_camus.py
allp = np.unique(np.concatenate([pats]))
# rebuild run_camus.py's split: same seed over all 500 patients
import glob
all500 = np.array(sorted(set(np.load(sorted(glob.glob(str(Path(sys.argv[2]) / "camus128_part*.npz")))[0])["patient"]))) if len(sys.argv) > 2 else None
CL = ["Good", "Medium", "Poor"]
keep_cal = {"Good": 1.0, "Medium": 1.0, "Poor": 0.25}
keep_test = {"Good": 0.25, "Medium": 1.0, "Poor": 1.0}
alphas, S = (0.05, 0.10), 500
scores = [k[2:] for k in Z.files if k.startswith("s_")]
if all500 is not None:
    rng0 = np.random.default_rng(cfg["seed"]); pp = all500.copy(); rng0.shuffle(pp)
    ev = pp[cfg["n_train"] + cfg["n_comb"]:]
else:
    raise SystemExit("give the CAMUS npz folder as the second argument to rebuild the patient split")
iev = np.isin(P_, ev); evp = np.unique(P_[iev])
# acceptance rate by class: evaluation vs combiner patients (assumption check for the estimated rho)
icb = ~iev
acc = {c: dict(eval_ok_rate=float(np.mean(~fail[iev & (Q_ == c)])), comb_ok_rate=float(np.mean(~fail[icb & (Q_ == c)])),
               n_eval=int(np.sum(iev & (Q_ == c))), n_comb=int(np.sum(icb & (Q_ == c)))) for c in CL}
out = {"keep_cal": keep_cal, "keep_test": keep_test, "acceptance_by_class": acc, "scores": {}}
for name in scores:
    s = Z["s_" + name]
    r = {}
    for alpha in alphas:
        fu, fw, fe, bnd, pis, rhos = [], [], [], [], [], []
        for k in range(S):
            g = np.random.default_rng(5000 + k); perm = g.permutation(evp)
            cp, tp = perm[: len(perm) // 2], perm[len(perm) // 2:]
            u = g.random(len(s))
            kc = np.array([keep_cal[q] for q in Q_]); kt = np.array([keep_test[q] for q in Q_])
            ci = np.nonzero(np.isin(P_, cp) & ~fail & (u < kc))[0]
            ti = np.nonzero(np.isin(P_, tp) & ~fail & (u < kt))[0]
            pi = np.array([np.mean(Q_[ci] == c) for c in CL]); rho = np.array([np.mean(Q_[ti] == c) for c in CL])
            if np.any(pi == 0):
                continue
            # estimated rho: observed test mix (all frames kept, ok or not) times calibration acceptance rate
            tall = np.nonzero(np.isin(P_, tp) & (u < kt))[0]; call = np.nonzero(np.isin(P_, cp) & (u < kc))[0]
            q_obs = np.array([np.mean(Q_[tall] == c) for c in CL])
            a_c = np.array([np.mean(~fail[call][Q_[call] == c]) if np.any(Q_[call] == c) else 1.0 for c in CL])
            rho_hat = q_obs * a_c; rho_hat = rho_hat / rho_hat.sum()
            ix = {c: j for j, c in enumerate(CL)}
            cidx = np.array([ix[q] for q in Q_[ci]]); tidx = np.array([ix[q] for q in Q_[ti]])
            pu = cf.pvalues_upper(s[ci], s[ti])
            w = rho / pi; pw = cf.weighted_pvalues_upper(s[ci], w[cidx], s[ti], w[tidx])
            wh = rho_hat / pi; pe = cf.weighted_pvalues_upper(s[ci], wh[cidx], s[ti], wh[tidx])
            fu.append(np.mean(pu <= alpha)); fw.append(np.mean(pw <= alpha)); fe.append(np.mean(pe <= alpha))
            bnd.append(alpha + 0.5 * np.abs(rho - pi).sum()); pis.append(pi); rhos.append(rho)
        r[f"alpha_{alpha}"] = dict(n_splits=len(fu), far_unweighted=float(np.mean(fu)), far_unweighted_q95=float(np.quantile(fu, 0.95)),
                                  bound_prop3=float(np.mean(bnd)), far_weighted_oracle=float(np.mean(fw)),
                                  far_weighted_estimated=float(np.mean(fe)),
                                  pi_mean=np.mean(pis, 0).round(3).tolist(), rho_mean=np.mean(rhos, 0).round(3).tolist())
        print(name, alpha, json.dumps(r[f"alpha_{alpha}"]))
    out["scores"][name] = r
(res / "shift.json").write_text(json.dumps(out, indent=2))
print(json.dumps(acc, indent=2))
