# Summary

We compare three local-feature pipelines for estimating homographies on HPatches: SIFT + ratio test (A), SIFT + LightGlue (B), and SuperPoint + LightGlue (C). We select matching and RANSAC thresholds on 96 train sequences and evaluate on a separate 20-sequence test split. Across the 100 saved test pairs, C has the highest mean homography AUC at **60.05%**, compared with **52.20%** for B and **51.46%** for the SIFT baseline A.

# Code map

| Path | What it does |
| --- | --- |
| [src/dataset_load.py](src/dataset_load.py) | Downloads HPatches, validates the fixed splits, loads image pairs, and computes geometric errors and AUC. |
| [src/method_A.py](src/method_A.py) | Extracts SIFT or RootSIFT features and matches them with Lowe's ratio test. |
| [src/method_B.py](src/method_B.py) | Matches the same RootSIFT features as A with pretrained LightGlue. |
| [src/method_C.py](src/method_C.py) | Extracts SuperPoint features and matches them with pretrained LightGlue. |
| [src/train.py](src/train.py) | Searches matching and RANSAC thresholds and saves the settings with the highest train mean AUC. |
| [src/evaluate.py](src/evaluate.py) | Scores the test pairs and computes per-method AUCs and paired bootstrap intervals. |
| [src/stress_test.py](src/stress_test.py) | Measures sensitivity to synthetic brightness, shadow, rotation, and tilt. |
| [src/failure_examples.py](src/failure_examples.py) | Draws ground-truth and estimated homographies and matches for three selected examples. |
| [src/visualize_results.py](src/visualize_results.py) | Plots per-pair success matrices and animates synthetic transformations. |
| [src/demo.ipynb](src/demo.ipynb) | Previews HPatches and compares train and test AUC by sequence type. |
| [configs/](configs/) | Stores experiment settings and data-source metadata. |
| [splits/](splits/) | Stores the fixed HPatches train and test sequence lists. |

# Borrowed code, models, and data

| Source | Use in this project |
| --- | --- |
| [OpenCV](https://github.com/opencv/opencv) | Provides SIFT extraction, descriptor matching, image transforms, and RANSAC homography estimation. |
| [LightGlue source at the pinned commit](https://github.com/cvg/LightGlue/tree/5a650c444718caffc2669dc0094cde908f42dd73) | Installed as an upstream Python dependency. The project calls its public APIs from methods B and C. |
| [SIFT LightGlue checkpoint](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sift_lightglue.pth) and [SuperPoint LightGlue checkpoint](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_lightglue.pth) | Pretrained matchers for B and C, respectively. |
| [SuperPoint model paper](https://arxiv.org/abs/1712.07629) and [pretrained SuperPoint checkpoint](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth) | Pretrained keypoint detector and descriptor extractor for C, loaded via the LightGlue package. |
| [HPatches](https://github.com/hpatches/hpatches-dataset) and [Kaggle mirror](https://www.kaggle.com/datasets/javidtheimmortal/hpatches-sequence-release) | Supplies 116 full-image sequences and ground-truth homographies. The scripts download the Kaggle copy by default. |
| [Glue Factory](https://github.com/cvg/glue-factory) | Reference for the HPatches corner-error and AUC protocol implemented in `src/dataset_load.py`. |

The LightGlue revision and optional checkout are documented in [third_party/](third_party/). Codex assisted with this README and updated the setup paths and figure exports in `src/demo.ipynb`.

# Setup and experiments

## Install from a fresh clone

Use Git and Python 3.10 or newer. From a terminal, run:

```bash
git clone https://github.com/StevenZBX/CS-117-Final-Project.git
cd CS-117-Final-Project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows PowerShell, create the environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`.

On the first run, the scripts download HPatches through KaggleHub and the relevant model weights from the linked LightGlue release. Allow about 2 GB for HPatches. To use a local copy, extract it to `data/hpatches-sequences-release/` or pass `--data PATH` to a data-dependent command. The expected directory contains the 116 `i_*` and `v_*` sequence folders. Commands select CUDA, MPS, or CPU automatically where supported. Use `--device cpu` to force CPU execution.

## Reproduce the experiments

Run from the repository root:

```bash
python src/train.py
python src/evaluate.py
python src/stress_test.py
python src/failure_examples.py
python src/visualize_results.py matrix
python src/visualize_results.py sweep
```

- **Parameter selection and test comparison.** The search evaluates three matching thresholds per method and eight RANSAC thresholds on the train split. Training saves the selected settings under `results/best_parameters/`. Evaluation loads them and writes 100 pair scores per method plus a summary. A subset such as `--methods A C` can be passed to both commands. The test summary covers the methods in that evaluation run, so run all three methods to produce the three-way comparison.
- **Synthetic stress test.** Uses 96 train images and changes brightness, shadow, rotation or tilt one factor at a time. Outputs are saved under `results/stress/`. A smaller run, `python src/stress_test.py --methods A --axes brightness --num-images 4 --output results/stress/quick`, checks the six brightness levels and writes a separate curve, examples, and CSVs for method A.
- **Failure examples and visualizations.** The failure-example script renders three selected cases with all methods. The matrix command redraws the test figure from existing pair CSVs. The sweep command animates rotation, tilt, and brightness by default. Use `--axis rotation` to run just the rotation sweep.
- **Quick baseline evaluation.** `python src/evaluate.py --methods A --output results/quick-baseline` uses the saved SIFT parameters to reproduce the baseline test scores without running the train search or downloading pretrained weights. The matrix is a data-free check once the test CSVs are available.
- **Notebook figures.** Run `python -m pip install -e ".[notebook]"` followed by `python -m jupyterlab`. Open `src/demo.ipynb` and run all cells with the project environment. The notebook reuses valid pair CSVs and regenerates missing scores. The **Train comparison** and **Test comparison** sections save the comparison figures to `results/`.

# Results

Mean homography AUC averages the AUCs at 1, 3, and 5 pixels, measured at a 480-pixel image short side. AUC uses the mean error of the four corners under the RANSAC-estimated homography. The test summary reports 95% bootstrap intervals using whole sequences as resampling units. Per-pair CSVs also record match counts, RANSAC inlier counts, and corner errors.

| Result | Produced by | Saved output |
| --- | --- | --- |
| SIFT + ratio-test test baseline, 51.46% mean AUC | `python src/evaluate.py --methods A` | [results/test_A.csv](results/test_A.csv) |
| Three-way test comparison, A 51.46%, B 52.20%, C 60.05% mean AUC | `python src/evaluate.py` | [A pair scores](results/test_A.csv), [B pair scores](results/test_B.csv), [C pair scores](results/test_C.csv), [test summary and intervals](results/test_summary.csv) |
| Train parameter search and selected settings | `python src/train.py` | [Best parameters](results/best_parameters/) and [A](results/train_A.csv), [B](results/train_B.csv), [C](results/train_C.csv) train scores |
| Train and test AUC by illumination and viewpoint | `src/demo.ipynb`, **Train comparison** and **Test comparison** sections | `results/train_comparison.png`, `results/test_comparison.png` |
| Synthetic stress curves and transformation examples | `python src/stress_test.py` | [Summary CSV](results/stress/stress_summary.csv), [A](results/stress/stress_A.csv), [B](results/stress/stress_B.csv), [C](results/stress/stress_C.csv) per-pair scores, [curves](results/stress/stress_test.png), [transformation examples](results/stress/stress_examples.png) |
| Three failure cases and individual match panels | `python src/failure_examples.py` | [Combined figure](results/failure_examples.png), [individual panels](results/failure_examples/) |
| Test success/failure matrix at the 5 px threshold | `python src/visualize_results.py matrix` | [Test matrix](results/test_matrix.png) |
| Rotation, tilt, and brightness sweeps | `python src/visualize_results.py sweep` | [Rotation GIF](results/sweep_rotation.gif) and [PNG](results/sweep_rotation.png), [tilt GIF](results/sweep_tilt.gif) and [PNG](results/sweep_tilt.png), [brightness GIF](results/sweep_brightness.gif) and [PNG](results/sweep_brightness.png) |
