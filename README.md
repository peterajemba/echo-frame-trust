# echotrust: when not to trust an echocardiography frame

Code and result summaries for the paper "When Not to Trust an Echocardiography Frame: Distribution-Free False-Alarm Control for Segmentation Quality Checks" (P. Ajemba, submitted).

A fixed segmentation model gives each frame a trust score. Two class-conditional conformal tests turn the score into **trust**, **review** or **reject**, with a finite-sample bound alpha on false alarms (acceptable frames rejected) and beta on misses (failed frames trusted). A weighted version keeps the false-alarm bound when the mix of image quality shifts.

## Data

The experiments use CAMUS (Leclerc et al., "Deep learning for segmentation using an open large-scale dataset in 2D echocardiography," IEEE Trans. Med. Imag. 38(9):2198-2210, 2019, doi:10.1109/TMI.2019.2900516). CAMUS is licensed CC BY-NC-SA 4.0 for non-commercial research and must be obtained from its authors. **This repository contains no CAMUS images, labels, per-frame scores or trained weights.**

1. Download the CAMUS NIfTI release from its authors.
2. `python3 data_prep/prepare_camus.py PATH_TO_CAMUS` writes `camus_out/camus128_part*.npz` (annotated end-diastole and end-systole frames at 128 x 128 with labels, pixel spacing and the quality grade). Copy them to `data/camus/`.

## Reproduce

```
python3 -m pip install -r requirements.txt
python3 -I tests/test_conformal.py                  # unit tests
python3 -I scripts/run_synthetic.py results/synthetic_hard \
  '{"epochs": 6, "train_p_art": 0.0, "pool_p_art": 0.5, "pool_sev": [0.4, 1.0]}'   # harder synthetic run
python3 -I scripts/analyze_scores.py results/synthetic_hard    # non-randomized p-values (Table I)
python3 -I scripts/sim_shift.py results/sim_shift              # quality-mix shift simulation (Table II)
bash scripts/run_cv.sh data/camus results/camus_cv  # five-fold CAMUS rotation, pooling and figures
```

Full-size check: `python3 data_prep/prepare_camus_native_gt.py PATH_TO_CAMUS` writes `camus_out/camus_native_gt.npz` (native-size reference outlines). Then

```
python3 -I scripts/camus_native.py results/camus_cv data/camus camus_out/camus_native_gt.npz results/camus_native
python3 -I scripts/camus_cv.py results/camus_native data/camus   # rerun the analysis with native-size failure labels
```

Everything runs on CPU. Each CAMUS fold trains five small U-Nets and took about an hour on one machine.

## Layout

- `echotrust/conformal.py`: conformal p-values, the three-way rule, weighted p-values, Benjamini-Hochberg
- `echotrust/scores.py`: max-softmax, boundary entropy, ensemble disagreement, anatomical score, learned combination
- `echotrust/shape.py`: anatomical plausibility checks
- `echotrust/model.py`: small U-Net and ensemble training (PyTorch)
- `echotrust/metrics.py`: Dice, Hausdorff distance, AUROC, AURC
- `echotrust/synthetic.py`: cartoon apical views with artifacts (for testing only)
- `echotrust/camus.py`: CAMUS NIfTI and npz loaders (NIfTI arrays are stored lateral by depth; all frames are transposed)
- `scripts/run_camus.py`: one CAMUS fold (`run_camus.py DATA OUT FOLD`)
- `scripts/camus_cv.py`: pools the five folds into `cv_results.json` (Tables III and IV)
- `scripts/make_tmi_figures.py`: Figs. 1-3
- `scripts/camus_native.py`: recomputes Dice, Hausdorff distance and failure labels at each frame's native size
- `scripts/camus_decisions.py`, `scripts/camus_shift.py`, `scripts/analyze_scores.py`: single-fold checks
- `data_prep/prepare_camus.py`, `data_prep/prepare_camus_native_gt.py`: data preparation

## Results

`results/` holds the summaries behind every number in the paper: `camus_cv/cv_results.json` (pooled five-fold results), `camus_cv/fold*_results.json`, `camus_cv/figure_numbers.json`, `synthetic*/results_nonrandom.json` and `sim_shift/shift.json`; `camus_native/native_summary.json` and `camus_native/cv_results_native_labels.json` hold the full-size check.

## Licence

Code: MIT (see LICENSE). CAMUS data and anything derived from it remain under the CAMUS licence.
