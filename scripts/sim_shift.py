"""Monte Carlo check of the false-alarm bound under a shift in image-quality mix.

Acceptable frames come in three quality classes (good, medium, poor) whose trust scores
differ. Calibration uses one class mix, deployment another. We compare
  unweighted conformal : FAR can exceed alpha; Lemma 2 bounds the excess by the total
                         variation distance between the two score distributions
  weighted conformal   : weights q(class)/p(class); FAR <= alpha when the shift is in the
                         class mix only (Tibshirani et al. 2019)
The class score distributions are made up for the simulation; only the comparison matters.
Usage: python3 -I scripts/sim_shift.py OUTDIR"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import norm
from echotrust import conformal as cf

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
mu = np.array([0.0, 0.7, 1.6])                     # class means of the score among ok frames
p_cal = np.array([0.40, 0.45, 0.15]); n_cal = 400; alpha = 0.10; R = 20000
grid = np.linspace(-6, 9, 20001); dx = grid[1] - grid[0]
def dens(pi): return sum(pi[c] * norm.pdf(grid, mu[c], 1) for c in range(3))
rows = []
for shift in (0.0, 0.25, 0.5, 0.75):
    q = (1 - shift) * p_cal + shift * np.array([0.1, 0.3, 0.6])
    tv = 0.5 * np.sum(np.abs(dens(q) - dens(p_cal))) * dx
    rng = np.random.default_rng(int(shift * 100))
    hit_u = hit_w = 0
    for _ in range(R):
        cc = rng.choice(3, n_cal, p=p_cal); sc = rng.normal(mu[cc], 1)
        ct = rng.choice(3, p=q); st = rng.normal(mu[ct], 1)
        hit_u += cf.pvalues_upper(sc, np.array([st]))[0] <= alpha
        w = q / p_cal
        hit_w += cf.weighted_pvalues_upper(sc, w[cc], np.array([st]), w[ct])[0] <= alpha
    se = np.sqrt(alpha * (1 - alpha) / R)
    rows.append(dict(shift=shift, tv=round(float(tv), 4), far_unweighted=hit_u / R,
                     bound_alpha_plus_tv=round(alpha + float(tv), 4), far_weighted=hit_w / R, mc_se=round(float(se), 4)))
    print(rows[-1])
(out / "shift.json").write_text(json.dumps(dict(alpha=alpha, n_cal=n_cal, R=R, class_means=mu.tolist(),
                                                p_cal=p_cal.tolist(), rows=rows), indent=2))
