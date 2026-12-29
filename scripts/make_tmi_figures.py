"""Figures for the TMI manuscript, from the five-fold CAMUS scores.
Usage: python3 -I scripts/make_tmi_figures.py results/camus_cv data/camus OUTDIR
Fig. 1: per-split false-alarm rate over the 2,500 fold-splits (same splits as camus_cv.py), alpha 0.05 and 0.10.
Fig. 2: share of failed test frames rejected against alpha (0.01 to 0.20), 100 splits per fold.
Fig. 3: learned-score distributions of acceptable and failed frames (all 2,000 frames, as ranks within fold),
        with the 95th percentile of acceptable frames marked."""
import sys, glob, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from echotrust import conformal as cf

cv, npzdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
all500 = np.array(sorted(set(np.load(sorted(glob.glob(str(npzdir / "camus128_part*.npz")))[0])["patient"])))
g0 = np.random.default_rng(0); pats = all500.copy(); g0.shuffle(pats); folds = np.array_split(pats, 5)
names = ["msp", "entropy", "ens_dice", "shape", "learned"]
labels = {"msp": "Max-softmax", "entropy": "Boundary entropy", "ens_dice": "Ensemble disagreement", "shape": "Anatomical", "learned": "Learned"}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
Z = [np.load(cv / f"fold{f}" / "scores.npz") for f in range(5)]
ev = [np.isin(Z[f]["patient"], folds[f]) for f in range(5)]

# Fig. 2: per-split FAR, same splits as camus_cv.py
far = {n: {a: [] for a in (0.05, 0.10)} for n in names}
for f in range(5):
    P_, fail = Z[f]["patient"], Z[f]["fail"].astype(bool); evp = np.unique(P_[ev[f]])
    for k in range(500):
        g = np.random.default_rng(1000 + k); p = g.permutation(evp)
        ci = np.isin(P_, p[:50]); ti = np.isin(P_, p[50:])
        for n in names:
            s = Z[f]["s_" + n]; pok = cf.pvalues_upper(s[ci & ~fail], s[ti & ~fail])
            for a in (0.05, 0.10):
                far[n][a].append(np.mean(pok <= a))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=False)
for j, a in enumerate((0.05, 0.10)):
    ax[j].boxplot([far[n][a] for n in names], whis=(5, 95), showfliers=False, showmeans=True,
                  meanprops=dict(marker="o", markersize=3, markerfacecolor="k", markeredgecolor="k"),
                  medianprops=dict(color="0.4"))
    ax[j].axhline(a, color="k", ls="--", lw=0.8)
    ax[j].set_xticks(range(1, 6)); ax[j].set_xticklabels(["Max-\nsoftmax", "Boundary\nentropy", "Ensemble", "Anatomical", "Learned"], fontsize=7)
    ax[j].set_title(f"alpha = {a:.2f}"); ax[j].set_ylabel("False-alarm rate per split")
fig.tight_layout(); fig.savefig(out / "fig1_far_splits.pdf"); plt.close(fig)

# Fig. 3: failures rejected against alpha, 100 splits per fold
grid = np.round(np.arange(0.01, 0.201, 0.01), 2); rej = {n: np.zeros(len(grid)) for n in names}; nf = 0
for f in range(5):
    P_, fail = Z[f]["patient"], Z[f]["fail"].astype(bool); evp = np.unique(P_[ev[f]])
    for k in range(100):
        g = np.random.default_rng(1000 + k); p = g.permutation(evp)
        ci = np.isin(P_, p[:50]); ti = np.isin(P_, p[50:]); nf += int((ti & fail).sum())
        for n in names:
            s = Z[f]["s_" + n]; pok = cf.pvalues_upper(s[ci & ~fail], s[ti & fail])
            rej[n] += (pok[:, None] <= grid[None, :]).sum(0)
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for n, m in zip(names, "osd^v"):
    ax.plot(grid, rej[n] / nf, marker=m, ms=2.5, lw=0.9, label=labels[n])
ax.set_xlabel("alpha (false-alarm level)"); ax.set_ylabel("Failed frames rejected"); ax.set_ylim(0, 1); ax.grid(alpha=0.3, lw=0.4)
ax.legend(frameon=False, fontsize=6.5, loc="lower right"); fig.tight_layout(); fig.savefig(out / "fig2_power.pdf"); plt.close(fig)

# Fig. 1: learned-score distributions, pooled over the five evaluation folds (scores are on one scale per fold;
# shown as within-fold ranks so the folds can be pooled), with the regions for one split of fold 0.
r_ok, r_fl = [], []
for f in range(5):
    s = Z[f]["s_learned"][ev[f]]; fl = Z[f]["fail"].astype(bool)[ev[f]]
    rk = (np.argsort(np.argsort(s)) + 0.5) / len(s); r_ok.append(rk[~fl]); r_fl.append(rk[fl])
r_ok, r_fl = np.concatenate(r_ok), np.concatenate(r_fl)
fig, ax = plt.subplots(figsize=(3.4, 2.2)); bins = np.linspace(0, 1, 26)
ax.hist(r_ok, bins=bins, density=True, alpha=0.55, color="0.55", label=f"Acceptable ({len(r_ok):,})")
ax.hist(r_fl, bins=bins, density=True, alpha=0.75, color="tab:red", histtype="stepfilled", label=f"Failed ({len(r_fl)})")
t95 = np.quantile(r_ok, 0.95); ax.axvline(t95, color="k", ls="--", lw=0.8)
ax.text(t95 - 0.01, ax.get_ylim()[1] * 0.92, "reject if\nabove", ha="right", va="top", fontsize=6.5)
ax.set_xlabel("Learned trust score (rank within fold)"); ax.set_ylabel("Density"); ax.legend(frameon=False, fontsize=6.5, loc="upper left")
fig.tight_layout(); fig.savefig(out / "fig3_scores.pdf"); plt.close(fig)
json.dump({n: {str(a): [float(np.mean(far[n][a])), float(np.quantile(far[n][a], 0.95))] for a in (0.05, 0.10)} for n in names}
          | {"power": {n: dict(zip(map(str, grid), (rej[n] / nf).round(3).tolist())) for n in names}, "n_failed_test_frames_fig3": nf},
          open(out / "figure_numbers.json", "w"), indent=1)
print("done")
