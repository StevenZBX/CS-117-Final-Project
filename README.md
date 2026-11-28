# Project overview

This project compares SIFT + ratio test (A), SIFT + LightGlue (B), and SuperPoint + LightGlue (C) on HPatches. It selects each method's best matching parameters on 96 train sequences and evaluates them on 20 separate test sequences, with CSV results and notebook visualizations.

# Environment setup

Use Python 3.10+ and Git. Open a terminal and run:

```bash
git clone https://github.com/StevenZBX/CS-117-Final-Project.git
cd CS-117-Final-Project
python3 -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate
```

```powershell
# Windows PowerShell (use python instead of python3 when creating the environment)
.\.venv\Scripts\Activate.ps1
```

From the project root, install all dependencies with one command:

```bash
pip install -e .
```

`pyproject.toml` declares the dependencies, including the pinned LightGlue revision and its dependencies. No separate requirements installation or LightGlue clone is needed. `train.py` selects matching parameters for the three pretrained/baseline methods.

The dataset is downloaded automatically if `data/hpatches-sequences-release/` is absent. Initial setup and model-weight downloads require internet access. Devices are selected automatically in the order CUDA → MPS → CPU; use `--device cuda`, `--device mps`, or `--device cpu` to choose explicitly.

# How to get results

Run both commands from the project root:

```bash
python scripts/train.py
python scripts/evaluate.py
```

Both default to A, B, and C. To run a subset, add the same selection to both commands, for example `--methods A C`.

- `train.py` searches, using only the 96 train sequences, three matching-parameter values per method crossed with nine RANSAC thresholds (matching runs once per value; RANSAC reuses the matches). It selects the combination with the highest mean homography AUC@1/3/5px (see below), saves each method's best matching parameter and RANSAC threshold to `configs/best_parameters/A.csv`, `B.csv`, and `C.csv`, and the best candidate's 480 pair scores to `results/train_A.csv`, `train_B.csv`, and `train_C.csv`.
- `evaluate.py` loads those saved parameters and uses only the 20 test sequences. It saves 100 pair scores per method to `results/test_A.csv`, `test_B.csv`, and `test_C.csv`, and the final comparison of the methods evaluated in that run to `results/test_summary.csv`.
- Successful re-runs overwrite the corresponding outputs. Training here means parameter selection, not training neural-network weights.

# Metrics

The primary comparison is RANSAC homography accuracy; MMA and match counts are diagnostics.

**Homography accuracy (primary).** A homography is estimated from each method's matches alone with OpenCV RANSAC (`cv2.findHomography`). The four corners of the reference image (`1.ppm`) are warped by this estimate and by the ground-truth homography, and the corner error is their mean distance. Too few matches and too many outliers both increase this error, so it balances precision and recall. Following LightGlue's HPatches protocol, errors and RANSAC thresholds are expressed in pixels at a 480px image short side, so a threshold means the same for every sequence regardless of image size. Homography AUC@1/3/5px is the normalized area under the cumulative corner-error curve over all pairs, computed as in glue-factory. Parameter selection uses the mean of the three AUCs.

`test_summary.csv` reports each method's AUCs and every pairwise difference with a 95% bootstrap interval. Whole sequences are resampled, because the five pairs of a sequence are correlated, and all methods share the resamples. A difference whose interval includes 0 is not distinguishable on this 20-sequence test split.

Each pair row in the per-method CSVs contains:

- `num_matches` and `mma@1` … `mma@10`: mean matching accuracy, the fraction of returned matches whose ground-truth reprojection error is below 1–10 resized-image pixels. This measures precision only; stricter filters always raise it.
- `num_inliers`: RANSAC inlier count.
- `h_error`: corner error in resized-image pixels; `h_error_norm`: the same error at a 480px short side, used for AUC. Both are `inf` when there are fewer than 4 matches or estimation fails.

All of these settings (normalization, RANSAC candidates and iterations, AUC thresholds, bootstrap samples) are in the `homography` section of `configs/experiment.json`.

# Synthetic stress test

```bash
python scripts/stress_test.py
```

A separate diagnostic that shows where each method starts to fail. Each source image (the reference `1.ppm` of a train sequence, all 96 by default; `--num-images N` uses fewer) is paired with a synthetic copy whose change is known exactly. One factor changes at a time, over six increasing levels; the first level is no change:

- `brightness`: global intensity gain 1 → 0.06, requantized to 8 bits.
- `shadow`: a linear ramp from gain 1 to 0.05 across the image, in a random direction.
- `rotation`: in-plane rotation 0 → 180°.
- `tilt`: out-of-plane rotation of the image plane 0 → 75° about a random in-plane axis, seen by a pinhole camera with a ~53° field of view.

It uses the saved train parameters and the same scoring as `evaluate.py`, never selects parameters and never reads the test split. It writes per-pair scores to `results/stress_A.csv`, `stress_B.csv`, and `stress_C.csv`; mean AUC per method, factor and level with a 95% bootstrap interval over source images to `results/stress_summary.csv`; the curves to `results/stress_test.png`; and one image at every level to `results/stress_examples.png`.

Limits: changes are a single plane warp or a pixel-wise gain, so there is no parallax, occlusion, cast shadow or specularity, and real cameras would partly undo a global darkening with exposure. SuperPoint and LightGlue were pretrained on synthetic homographies with photometric augmentation, so this setting is close to their training data. Read it as controlled behavior per factor, not as a replacement for the HPatches test.

# Failure examples

```bash
python scripts/failure_examples.py
```

Draws one pair per method where it fails and another method succeeds, showing all three methods on each pair, with correct (green) and wrong (red) matches and the true (cyan) and RANSAC-estimated (yellow) outlines, to `results/failure_examples.png`: A fails on test `i_miniature` 1→5, B fails on test `i_pool` 1→3 (day vs night), and C fails on a 90° synthetic rotation of a train image. Each panel is also saved without a title to `results/failure_examples/` for slides.

# Success/failure visualizations

```bash
python scripts/visualize_results.py matrix            # results/test_matrix.png (add --split train for train)
python scripts/visualize_results.py sweep             # results/sweep_rotation.gif, sweep_tilt.gif, sweep_brightness.gif
```

- `matrix` reads the saved per-pair CSVs and colors every pair × method by corner error (< 1px, 1–3px, 3–5px, ≥ 5px fail, no homography), grouped into illumination and viewpoint sequences, with each method's success count.
- `sweep` changes one synthetic factor continuously on a train image (`--sequence`, default `i_ajuntament`) and animates A/B/C's matches, true and estimated outlines, and the corner error traced against the change. Each GIF's last frame is also saved as a PNG. `--dpi` trades sharpness for file size (about 5–8 MB at the default).
