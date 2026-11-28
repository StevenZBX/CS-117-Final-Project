"""Failure examples: one pair per method where it fails and another method succeeds.

Each row shows all three methods (A, B, C) on the same pair, with their saved train parameters;
the row label names the failing method and the one that works. Each panel is also saved untitled
to results/failure_examples/<row>_<sequence>_<value>_<method>.png for slides. Lines are matches: green if the ground-truth reprojection error is
below 3px, red otherwise (at most 200 drawn, sampled at random). On the right image, the cyan
outline is image 0's border under the ground-truth homography and the yellow dashed outline is
under the RANSAC estimate; the title gives their mean corner error at a 480px short side.

Cases (chosen from results/test_*.csv and results/stress_*.csv):
- A fails, B succeeds on i_miniature 1->5: same SIFT keypoints, so the matcher is the difference.
- B fails, C succeeds on i_pool 1->3 (day vs night): SIFT features themselves break down.
- C fails, A succeeds on a 90-degree synthetic rotation: SuperPoint is not rotation invariant.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from dataset_load import ROOT, get_data_root, load_image, load_pairs, errors
from evaluate import LABELS, load_best_config, build_backends, match_points
from stress_test import synthesize

CASES = [  # failing method, contrasting method, source, sequence, target index or rotation
    ("A", "B", "hpatches", "i_miniature", 5),
    ("B", "C", "hpatches", "i_pool", 3),
    ("C", "A", "rotation", "i_ajuntament", 90),
]
CORRECT_PX = 3
MAX_LINES = 200


def load_case(data, source, sequence, value, max_side):
    if source == "hpatches":
        return (*load_pairs(data / sequence, value, max_side), f"HPatches test {sequence} 1->{value}")
    image0, _ = load_image(data / sequence / "1.ppm", max_side)
    image1, H = synthesize(image0, source, value, 0.)
    return image0, image1, H, f"Synthetic {source} {value} deg of train {sequence}/1.ppm"


def estimate(p0, p1, shape, homography):
    """RANSAC as in evaluate.score_pairs: the threshold is given at the normalized short side."""
    scale = homography["normalized_short_side"] / min(shape)
    if len(p0) < 4:
        return None, np.zeros(len(p0), bool), scale
    cv2.setRNGSeed(0)
    H, mask = cv2.findHomography(p0, p1, cv2.RANSAC, homography["ransac_reproj_threshold"] / scale,
                                 maxIters=homography["max_iters"], confidence=homography["confidence"])
    if H is None:
        return None, np.zeros(len(p0), bool), scale
    return H, mask.ravel().astype(bool), scale


def warp(H, points):
    q = np.column_stack([points, np.ones(len(points))]) @ H.T
    return q[:, :2] / q[:, 2:]


def draw(ax, image0, image1, H, p0, p1, estimated, inliers, scale, method, title=True):
    h0, w0 = image0.shape
    h1, w1 = image1.shape
    canvas = np.zeros((max(h0, h1), w0 + w1), np.uint8)
    canvas[:h0, :w0], canvas[:h1, w0:] = image0, image1
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=255)
    correct = errors(H, p0, p1) < CORRECT_PX
    rng = np.random.default_rng(0)
    shown = rng.permutation(len(p0))[:MAX_LINES]
    for want, color, alpha in ((False, "#e03131", .5), (True, "#2fb344", .7)):  # correct drawn on top
        for i in shown[correct[shown] == want]:
            ax.plot([p0[i, 0], p1[i, 0] + w0], [p0[i, 1], p1[i, 1]], "-", color=color, lw=.6, alpha=alpha)
    corners = np.array([[0, 0], [w0 - 1, 0], [w0 - 1, h0 - 1], [0, h0 - 1], [0, 0]], np.float64)
    truth = warp(H, corners)
    ax.plot(truth[:, 0] + w0, truth[:, 1], "-", color="#22d3ee", lw=2)
    if estimated is None:
        error = np.inf
    else:
        guess = warp(estimated, corners)
        ax.plot(guess[:, 0] + w0, guess[:, 1], "--", color="#fcc419", lw=2)
        error = float(np.mean(np.linalg.norm(guess[:4] - truth[:4], axis=1))) * scale
    ax.set_xlim(0, w0 + w1)
    ax.set_ylim(max(h0, h1), 0)
    ax.axis("off")
    verdict = "FAIL" if not error < 5 else "OK"
    if title:
        ax.set_title(f"{verdict}  {method}: {LABELS[method]}\n{len(p0)} matches, "
                     f"{(correct.mean() if len(p0) else 0):.0%} correct (<{CORRECT_PX}px), "
                     f"{int(inliers.sum())} RANSAC inliers, corner error {error:.1f}px",
                     fontsize=10, color="#c92a2a" if verdict == "FAIL" else "#2b8a3e")
    return error


def save_panel(path, image0, image1, *drawn):
    """One untitled panel at the canvas aspect ratio, for slides."""
    import matplotlib.pyplot as plt
    height = max(image0.shape[0], image1.shape[0])
    width = image0.shape[1] + image1.shape[1]
    fig = plt.figure(figsize=(8, 8 * height / width))
    draw(fig.add_axes((0, 0, 1, 1)), image0, image1, *drawn, title=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(args):
    import matplotlib.pyplot as plt
    config = json.loads(args.config.read_text())
    data = get_data_root(args.data)
    methods = sorted(LABELS)
    settings = {m: load_best_config(m, config, args.parameters) for m in methods}
    backends = build_backends(methods, config, args.cache, args.device, method_configs=settings)
    cv2.setNumThreads(config["opencv_threads"])
    panels = args.output.with_suffix("")
    panels.mkdir(parents=True, exist_ok=True)
    fig, grid = plt.subplots(len(CASES), len(methods), figsize=(10 * len(methods), 5.2 * len(CASES)))
    for row, (failing, contrast, source, sequence, value) in enumerate(CASES):
        image0, image1, H, label = load_case(data, source, sequence, value, config["max_side"])
        for col, method in enumerate(methods):
            p0, p1 = match_points(backends[method], image0, image1)
            estimated, inliers, scale = estimate(p0, p1, image0.shape, settings[method]["homography"])
            drawn = (H, p0, p1, estimated, inliers, scale, method)
            error = draw(grid[row, col], image0, image1, *drawn)
            save_panel(panels / f"{row + 1}_{sequence}_{value}_{method}.png", image0, image1, *drawn)
            print(f"{label}: {method} matches={len(p0)} inliers={int(inliers.sum())} corner_error={error:.1f}px")
        grid[row, 0].text(0, -0.13, f"{label}  ({failing} fails, {contrast} works)",
                          transform=grid[row, 0].transAxes, fontsize=11, weight="bold")
    fig.suptitle("Failure examples (each row: same pair, methods A, B, C)\n"
                 "green = correct match, red = wrong match; cyan = true outline, yellow dashed = RANSAC estimate",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .95), h_pad=3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=110)
    plt.close(fig)
    print(f"Saved {args.output} and panels in {panels}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--data", type=Path, help="Local dataset; otherwise local default or download")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/feature_cache")
    parser.add_argument("--parameters", type=Path, default=ROOT / "configs/best_parameters")
    parser.add_argument("--output", type=Path, default=ROOT / "results/failure_examples.png")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
