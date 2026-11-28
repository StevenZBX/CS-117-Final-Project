"""Synthetic stress test: A/B/C under controlled illumination and viewpoint changes.

Each source image (the reference 1.ppm of a train sequence) is paired with a synthetic copy
whose change is known exactly, so the ground-truth homography is exact. One factor changes at
a time, over increasing levels, to show where each method starts to fail.

This is a separate diagnostic, not part of train/test: it never selects parameters, uses the
saved train parameters, and never reads the test split. Scoring is the same as evaluate.py
(RANSAC homography corner error at a 480px short side, AUC@1/3/5px).
"""
import argparse
import json
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np
from dataset_load import ROOT, get_data_root, validate_splits, load_image, errors, score
from evaluate import (MODULES, LABELS, COLORS, validate_config, load_best_config, build_backends,
                      match_points, score_pairs, bootstrap_aucs, auc_names, error_auc, write_csv)

# Levels per factor, mildest first; the first level of every factor is "no change".
AXES = {
    "brightness": (1.0, 0.5, 0.3, 0.2, 0.12, 0.06),  # global gain on intensities
    "shadow": (1.0, 0.6, 0.4, 0.25, 0.12, 0.05),     # gain at the dark end of a linear ramp
    "rotation": (0, 30, 60, 90, 135, 180),           # in-plane rotation, degrees
    "tilt": (0, 15, 30, 45, 60, 75),                 # out-of-plane rotation of the plane, degrees
}
AXIS_LABELS = {"brightness": "Global brightness gain (lower is darker)",
               "shadow": "Shadow ramp: gain at the dark edge",
               "rotation": "In-plane rotation (degrees)",
               "tilt": "Out-of-plane tilt (degrees)"}
PHOTOMETRIC = {"brightness", "shadow"}
ROW_FIELDS = ["sequence", "axis", "level", "num_matches", "mma@3", "num_inliers", "h_error", "h_error_norm"]
SUMMARY_FIELDS = (["method", "axis", "level", "pairs"] + ["h_auc@1", "h_auc@3", "h_auc@5", "mean_h_auc"]
                  + ["ci_low", "ci_high", "mma@3", "num_matches", "num_inliers"])


def apply_gain(image, gain):
    """Multiply intensities by a gain (scalar or per-pixel map) and requantize to 8 bits."""
    return np.clip(np.rint(image.astype(np.float64) * gain), 0, 255).astype(np.uint8)


def shadow_gain(shape, level, direction):
    """Linear ramp from gain 1 to `level` across the image along `direction` (radians)."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    t = (x - (w - 1) / 2) * np.cos(direction) + (y - (h - 1) / 2) * np.sin(direction)
    t = (t - t.min()) / max(t.max() - t.min(), 1e-12)
    return 1 - (1 - level) * t


def rotation_homography(shape, degrees):
    """Rotate about the image center (pixel-center coordinates, as OpenCV/SIFT/SuperPoint use)."""
    h, w = shape
    return np.vstack([cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), degrees, 1.0), [0, 0, 1]])


def tilt_homography(shape, degrees, direction):
    """Homography of the image plane rotated out of plane by `degrees` about an in-plane axis.

    The plane is viewed by a pinhole camera whose focal length equals its distance, max(w, h),
    which is roughly a 53-degree field of view. The projected plane is then scaled and centered
    to fit the frame, so the whole image stays visible.
    """
    h, w = shape
    center = np.array([(w - 1) / 2, (h - 1) / 2])
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    axis = np.array([np.cos(direction), np.sin(direction), 0.])
    R, _ = cv2.Rodrigues(axis * np.deg2rad(degrees))
    plane = np.column_stack([corners - center, np.zeros(4)]) @ R.T
    f = max(w, h)
    projected = f * plane[:, :2] / (f + plane[:, 2:])
    low, high = projected.min(0), projected.max(0)
    fit = min((w - 1) / (high - low)[0], (h - 1) / (high - low)[1])
    target = (projected - (low + high) / 2) * fit + center
    return cv2.getPerspectiveTransform(corners.astype(np.float32), target.astype(np.float32)).astype(np.float64)


def synthesize(image, axis, level, direction):
    """Return (changed image, exact homography from `image` to it)."""
    h, w = image.shape
    if axis == "brightness":
        return apply_gain(image, level), np.eye(3)
    if axis == "shadow":
        return apply_gain(image, shadow_gain(image.shape, level, direction)), np.eye(3)
    if axis == "rotation":
        H = rotation_homography(image.shape, level)
    elif axis == "tilt":
        H = tilt_homography(image.shape, level, direction)
    else:
        raise ValueError(f"Unknown axis: {axis}")
    return cv2.warpPerspective(image, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=0), H


def source_ids(train_ids, count):
    """Evenly spread train sequences (sorted i_ then v_, so both categories are covered)."""
    if not 1 <= count <= len(train_ids):
        raise ValueError(f"--num-images must be between 1 and {len(train_ids)}")
    picks = np.unique(np.linspace(0, len(train_ids) - 1, count).round().astype(int))
    return [train_ids[i] for i in picks]


def variants(image, axes, rng):
    """All (axis, level, image1, H) for one source image. The no-change pair is the same object
    for every factor (image1 is image0), so it is matched once."""
    directions = {axis: rng.uniform(0, 2 * np.pi) for axis in axes}
    out = [(axis, AXES[axis][0], image, np.eye(3)) for axis in axes]
    for axis in axes:
        for level in AXES[axis][1:]:
            out.append((axis, level, *synthesize(image, axis, level, directions[axis])))
    return out


def run(args):
    config = json.loads(args.config.read_text())
    validate_config(config, args.methods)
    data = get_data_root(args.data)
    train_ids, _ = validate_splits(data, "train")
    ids = source_ids(train_ids, args.num_images)
    settings = {name: dict(config) if args.use_defaults else load_best_config(name, config, args.parameters)
                for name in args.methods}
    per_image = len(args.axes) * len(next(iter(AXES.values())))
    print(f"stress test: {len(ids)} train source images x {per_image} synthetic pairs "
          f"({', '.join(args.axes)}) per method")
    cv2.setNumThreads(config["opencv_threads"])
    with tempfile.TemporaryDirectory(prefix="stress_sift_") as cache:
        # Synthetic images are throwaway, so SIFT's disk cache goes to a temporary directory.
        backends = build_backends(args.methods, config, Path(cache), args.device, method_configs=settings)
        matched = {name: [] for name in args.methods}
        started = time.perf_counter()
        for i, sequence in enumerate(ids):
            image0, _ = load_image(data / sequence / "1.ppm", config["max_side"])
            rng = np.random.default_rng([args.seed, i])
            pairs = variants(image0, args.axes, rng)
            if i == 0:
                plot_examples(sequence, pairs, args.output / "stress_examples.png")
            for name in args.methods:
                cv2.setRNGSeed(0)
                unchanged = None
                for axis, level, image1, H in pairs:
                    if image1 is image0:  # the shared no-change pair: match it once
                        unchanged = unchanged or match_points(backends[name], image0, image1)
                        p0, p1 = unchanged
                    else:
                        p0, p1 = match_points(backends[name], image0, image1)
                    matched[name].append({"sequence": sequence, "axis": axis, "level": level,
                                          "num_matches": len(p0), "mma@3": score(errors(H, p0, p1), 3),
                                          "p0": p0, "p1": p1, "H": H, "shape": image0.shape[:2]})
            for backend in backends.values():
                if hasattr(backend[1], "clear_memory"):
                    backend[1].clear_memory()
            print(f"[{i+1}/{len(ids)}] {sequence} {time.perf_counter()-started:.1f}s", flush=True)
    results = {}
    for name in args.methods:
        scored = score_pairs(matched[name], settings[name]["homography"])
        results[name] = [{**{key: pair[key] for key in ("sequence", "axis", "level", "num_matches", "mma@3")},
                          **{key: row[key] for key in ("num_inliers", "h_error", "h_error_norm")}}
                         for pair, row in zip(matched[name], scored)]
        path = args.output / f"stress_{name}.csv"
        write_csv(path, results[name], ROW_FIELDS)
        print(f"Saved {path}")
    summary = summarize(results, args.axes, config)
    path = args.output / "stress_summary.csv"
    write_csv(path, summary, SUMMARY_FIELDS)
    print(f"Saved {path}")
    print_summary(summary, args.axes)
    plot_curves(summary, args.axes, len(ids), args.output / "stress_test.png")
    print(f"Saved {args.output / 'stress_test.png'} and {args.output / 'stress_examples.png'}")


def summarize(results, axes, config):
    """Per method, factor and level: AUCs, a 95% bootstrap CI of mean AUC over source images,
    and mean MMA@3 / match / inlier counts."""
    homography = config["homography"]
    thresholds = homography["auc_thresholds"]
    if thresholds != [1, 3, 5]:
        raise ValueError("Summary columns assume AUC thresholds 1/3/5px")
    names = auc_names(config)
    out = []
    for axis in axes:
        for level in AXES[axis]:
            cell = {m: [r for r in rows if r["axis"] == axis and r["level"] == level] for m, rows in results.items()}
            draws = bootstrap_aucs(cell, thresholds, homography["bootstrap_samples"])
            for m, rows in cell.items():
                aucs = error_auc([r["h_error_norm"] for r in rows], thresholds)
                low, high = np.percentile(draws[m][:, -1], [2.5, 97.5])
                out.append({"method": m, "axis": axis, "level": level, "pairs": len(rows),
                            **dict(zip(names, aucs + [float(np.mean(aucs))])), "ci_low": low, "ci_high": high,
                            **{key: float(np.mean([r[key] for r in rows]))
                               for key in ("mma@3", "num_matches", "num_inliers")}})
    return out


def print_summary(summary, axes):
    methods = list(dict.fromkeys(row["method"] for row in summary))
    print("Mean homography AUC by level (95% bootstrap CI over source images):")
    for axis in axes:
        print(f"  {axis}")
        for level in AXES[axis]:
            cells = {row["method"]: row for row in summary if row["axis"] == axis and row["level"] == level}
            text = "  ".join(f"{m}={cells[m]['mean_h_auc']:.3f} [{cells[m]['ci_low']:.3f},{cells[m]['ci_high']:.3f}]"
                             for m in methods)
            print(f"    {level:>6g}: {text}")


def plot_curves(summary, axes, images, figure):
    import matplotlib.pyplot as plt
    methods = [m for m in LABELS if any(row["method"] == m for row in summary)]
    fig, grid = plt.subplots(2, len(axes), figsize=(4.2 * len(axes), 7.5), squeeze=False)
    for j, axis in enumerate(axes):
        for m in methods:
            rows = sorted((r for r in summary if r["method"] == m and r["axis"] == axis),
                          key=lambda r: AXES[axis].index(r["level"]))
            x = [r["level"] for r in rows]
            grid[0, j].plot(x, [r["mean_h_auc"] for r in rows], "o-", color=COLORS[m], label=f"{m}: {LABELS[m]}")
            grid[0, j].fill_between(x, [r["ci_low"] for r in rows], [r["ci_high"] for r in rows],
                                    color=COLORS[m], alpha=.15, linewidth=0)
            grid[1, j].plot(x, [r["num_inliers"] for r in rows], "o-", color=COLORS[m], label=m)
        grid[0, j].set(title=axis.capitalize(), ylim=(0, 1))
        grid[1, j].set(xlabel=AXIS_LABELS[axis], ylim=(0, None))
        for ax in grid[:, j]:
            if axis in PHOTOMETRIC:
                ax.set_xscale("log")  # gains are multiplicative
                ax.minorticks_off()
                ax.invert_xaxis()  # darker to the right, so harder is rightward as for geometry
            ax.set_xticks(AXES[axis], [f"{level:g}" for level in AXES[axis]])
            ax.grid(alpha=.25)
    grid[0, 0].set_ylabel("Mean homography AUC@1/3/5px (95% CI)")
    grid[1, 0].set_ylabel("Mean RANSAC inliers per pair")
    grid[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Synthetic stress test | {images} train source images per level", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .96))
    Path(figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150)
    plt.close(fig)


def plot_examples(sequence, pairs, figure):
    """One source image at every level of every factor, to show what the methods are given."""
    import matplotlib.pyplot as plt
    axes = list(dict.fromkeys(axis for axis, *_ in pairs))
    fig, grid = plt.subplots(len(axes), len(next(iter(AXES.values()))),
                             figsize=(15, 2.4 * len(axes)), squeeze=False)
    for i, axis in enumerate(axes):
        for j, (_, level, image, _) in enumerate(p for p in pairs if p[0] == axis):
            grid[i, j].imshow(image, cmap="gray", vmin=0, vmax=255)
            grid[i, j].set_title(f"{axis} {level:g}", fontsize=9)
            grid[i, j].axis("off")
    fig.suptitle(f"Synthetic changes of {sequence}/1.ppm (first column: unchanged)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .96))
    Path(figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", choices=list(MODULES), default=list(MODULES))
    parser.add_argument("--axes", nargs="+", choices=list(AXES), default=list(AXES))
    parser.add_argument("--num-images", type=int, default=96, help="Train source images (1-96, evenly spread)")
    parser.add_argument("--seed", type=int, default=0, help="Seeds the shadow and tilt directions")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--data", type=Path, help="Local dataset; otherwise local default or download")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--parameters", type=Path, default=ROOT / "configs/best_parameters")
    parser.add_argument("--use-defaults", action="store_true", help="Use the base configuration instead of saved train parameters")
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods) or len(set(args.axes)) != len(args.axes):
        parser.error("Duplicate methods or axes")
    run(args)


if __name__ == "__main__":
    main()
