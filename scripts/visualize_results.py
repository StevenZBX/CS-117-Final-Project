"""Success/failure visualizations.

matrix: every pair x method of an evaluated split as one cell colored by homography corner
        error (read from results/<split>_A/B/C.csv; nothing is recomputed).
sweep:  an animated GIF that changes one synthetic factor continuously on one train image and
        shows A/B/C's matches (green correct, red wrong) and RANSAC outlines frame by frame, with
        the corner error of each method traced below.

    python scripts/visualize_results.py matrix [--split test]
    python scripts/visualize_results.py sweep [--axis rotation tilt brightness shadow]
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from dataset_load import ROOT, get_data_root, load_image, errors
from evaluate import LABELS, COLORS, read_results, load_best_config, build_backends, match_points
from failure_examples import estimate, warp, CORRECT_PX
from stress_test import synthesize

# Corner-error bins (px at a 480px short side) shared by both views.
BINS = [(1, "< 1px", "#1a7f37"), (3, "1-3px", "#7cc47f"), (5, "3-5px", "#f2c94c"),
        (np.inf, ">= 5px (fail)", "#d64545")]
NO_ESTIMATE = ("no homography", "#3b3b3b")
SUCCESS_PX = 5
SWEEPS = {"rotation": (np.arange(0, 180.1, 7.5), "In-plane rotation (degrees)"),
          "tilt": (np.arange(0, 80.1, 2.5), "Out-of-plane tilt (degrees)"),
          "brightness": (np.geomspace(1, 0.04, 25), "Global brightness gain"),
          "shadow": (np.geomspace(1, 0.03, 25), "Shadow ramp: gain at the dark edge")}
MAX_LINES = 150


def error_bin(error):
    if not np.isfinite(error):
        return len(BINS)
    return next(i for i, (limit, _, _) in enumerate(BINS) if error < limit)


def plot_matrix(args):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    results = {m: read_results(args.output / f"{args.split}_{m}.csv") for m in LABELS
               if (args.output / f"{args.split}_{m}.csv").is_file()}
    if not results:
        raise FileNotFoundError(f"No results/{args.split}_*.csv; run evaluate.py or train.py first")
    methods = list(results)
    sequences = list(dict.fromkeys(r["sequence"] for r in results[methods[0]]))
    ks = sorted({r["k"] for r in results[methods[0]]})
    gap = 1
    width = len(methods) * len(ks) + (len(methods) - 1) * gap
    grid = np.full((len(sequences), width), np.nan)
    values = {}
    for j, m in enumerate(methods):
        for r in results[m]:
            row, col = sequences.index(r["sequence"]), j * (len(ks) + gap) + ks.index(r["k"])
            grid[row, col] = error_bin(r["h_error_norm"])
            values[row, col] = r["h_error_norm"]
    colors = [c for *_, c in BINS] + [NO_ESTIMATE[1]]
    cmap = ListedColormap(colors)
    cmap.set_bad("white")
    height = max(5, .32 * len(sequences) + 2)
    fig, ax = plt.subplots(figsize=(2.2 + .5 * width, height))
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=-.5, vmax=len(colors) - .5, aspect="auto")
    if len(sequences) <= 40:  # numbers are unreadable on the 96-sequence train split
        for (row, col), error in values.items():
            text = "-" if not np.isfinite(error) else f"{error:.0f}" if error >= 10 else f"{error:.1f}"
            ax.text(col, row, text, ha="center", va="center", fontsize=6.5,
                    color="white" if grid[row, col] in (0, 3, 4) else "black")
    ax.set_yticks(range(len(sequences)), sequences, fontsize=8)
    ax.set_xticks([j * (len(ks) + gap) + i for j in range(len(methods)) for i in range(len(ks))],
                  [f"1-{k}" for _ in methods for k in ks], fontsize=7)
    ax.tick_params(length=0)
    for j, m in enumerate(methods):
        rows = results[m]
        ok = sum(r["h_error_norm"] < SUCCESS_PX for r in rows)
        center = j * (len(ks) + gap) + (len(ks) - 1) / 2
        ax.text(center, -1.2, f"{m}: {LABELS[m]}\n{ok}/{len(rows)} pairs < {SUCCESS_PX}px",
                ha="center", va="bottom", fontsize=10, weight="bold", color=COLORS[m])
    split_row = sum(s.startswith("i_") for s in sequences)
    if 0 < split_row < len(sequences):
        ax.axhline(split_row - .5, color="black", lw=1.5)
        for label, center in (("illumination", (split_row - 1) / 2),
                              ("viewpoint", (split_row + len(sequences) - 1) / 2)):
            ax.text(width - .5 + .3, center, label, rotation=270, ha="left", va="center", fontsize=10,
                    weight="bold", color="#555555")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(handles=[Patch(color=c, label=l) for _, l, c in BINS] + [Patch(color=NO_ESTIMATE[1], label=NO_ESTIMATE[0])],
              loc="upper center", bbox_to_anchor=(.5, -.04), ncol=5, fontsize=8, frameon=False)
    fig.suptitle(f"HPatches {args.split}: homography corner error per pair (px at 480px short side; "
                 f"columns are image pairs 1->k)", fontsize=11, y=.995)
    fig.tight_layout()
    path = args.output / f"{args.split}_matrix.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def corner_error(estimated, H, shape, scale):
    if estimated is None:
        return np.inf
    h, w = shape
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)
    return float(np.mean(np.linalg.norm(warp(estimated, corners) - warp(H, corners), axis=1))) * scale


def plot_sweeps(args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection
    config = json.loads(args.config.read_text())
    data = get_data_root(args.data)
    methods = list(LABELS)
    settings = {m: load_best_config(m, config, args.parameters) for m in methods}
    backends = build_backends(methods, config, args.cache, args.device, method_configs=settings)
    cv2.setNumThreads(config["opencv_threads"])
    image0, _ = load_image(data / args.sequence / "1.ppm", config["max_side"])
    h0, w0 = image0.shape
    corners = np.array([[0, 0], [w0 - 1, 0], [w0 - 1, h0 - 1], [0, h0 - 1], [0, 0]], np.float64)
    for axis in args.axis:
        levels, xlabel = SWEEPS[axis]
        frames = []
        for level in levels:
            image1, H = synthesize(image0, axis, float(level), 0.)
            frame = {"level": float(level), "image1": image1, "H": H, "methods": {}}
            for m in methods:
                p0, p1 = match_points(backends[m], image0, image1)
                estimated, inliers, scale = estimate(p0, p1, image0.shape, settings[m]["homography"])
                frame["methods"][m] = {"p0": p0, "p1": p1, "correct": errors(H, p0, p1) < CORRECT_PX,
                                       "estimated": estimated, "error": corner_error(estimated, H, image0.shape, scale)}
            for backend in backends.values():
                if hasattr(backend[1], "clear_memory"):
                    backend[1].clear_memory()
            frames.append(frame)
            print(f"{axis} {level:g}: " + "  ".join(f"{m}={f['error']:.1f}px" for m, f in frame["methods"].items()),
                  flush=True)

        # Size the figure so each side-by-side pair fills the width.
        width, pair_height = 11, 11 * .96 * h0 / (2 * w0)
        fig = plt.figure(figsize=(width, pair_height * len(methods) / .8 + 3.2))
        grid = fig.add_gridspec(len(methods) + 1, 1, height_ratios=[pair_height] * len(methods) + [2.2],
                                hspace=.22, left=.02, right=.98, top=.93, bottom=.06)
        pair_axes = [fig.add_subplot(grid[i]) for i in range(len(methods))]
        curve = fig.add_subplot(grid[-1])
        box = curve.get_position()
        curve.set_position([.08, box.y0, .89, box.height])  # room for the y label
        rng = np.random.default_rng(0)
        cap = 100.  # failures are drawn at the top of the log-scale curve

        def draw(index):
            frame = frames[index]
            canvas = np.zeros((h0, 2 * w0), np.uint8)
            canvas[:, :w0], canvas[:, w0:] = image0, frame["image1"]
            for ax, m in zip(pair_axes, methods):
                ax.clear()
                ax.imshow(canvas, cmap="gray", vmin=0, vmax=255)
                f = frame["methods"][m]
                shown = rng.permutation(len(f["p0"]))[:MAX_LINES]
                for want, color, alpha in ((False, "#ff4d4d", .55), (True, "#3ddc68", .8)):
                    pick = shown[f["correct"][shown] == want]
                    segments = np.stack([f["p0"][pick], f["p1"][pick] + [w0, 0]], axis=1) if len(pick) else []
                    ax.add_collection(LineCollection(segments, colors=color, linewidths=.7, alpha=alpha))
                truth = warp(frame["H"], corners)
                ax.plot(truth[:, 0] + w0, truth[:, 1], "-", color="#22d3ee", lw=1.8)
                if f["estimated"] is not None:
                    guess = warp(f["estimated"], corners)
                    ax.plot(guess[:, 0] + w0, guess[:, 1], "--", color="#fcc419", lw=1.8)
                ok = f["error"] < SUCCESS_PX
                ax.set_xlim(0, 2 * w0)
                ax.set_ylim(h0, 0)
                ax.axis("off")
                error = "no homography" if not np.isfinite(f["error"]) else f"corner error {f['error']:.1f}px"
                ax.set_title(f"{'OK' if ok else 'FAIL'}   {m}: {LABELS[m]}   |   {len(f['p0'])} matches, "
                             f"{(f['correct'].mean() if len(f['p0']) else 0):.0%} correct, {error}",
                             fontsize=10, color="#2b8a3e" if ok else "#c92a2a", loc="left")
            curve.clear()
            x = [fr["level"] for fr in frames[:index + 1]]
            for m in methods:
                y = [float(np.clip(fr["methods"][m]["error"], .1, cap)) for fr in frames[:index + 1]]
                curve.plot(x, y, "o-", ms=3, color=COLORS[m], label=f"{m}: {LABELS[m]}")
            curve.axhline(SUCCESS_PX, color="gray", ls=":", lw=1)
            curve.text(levels[0], SUCCESS_PX * 1.15, f"{SUCCESS_PX}px", fontsize=8, color="gray")
            curve.set(yscale="log", ylim=(.1, cap * 1.5), xlim=(min(levels), max(levels)), xlabel=xlabel,
                      ylabel=f"Corner error (px, clipped to 0.1-{cap:g})")
            if axis in ("brightness", "shadow"):
                curve.set_xscale("log")
                curve.minorticks_off()
                ticks = [t for t in (1, .5, .3, .2, .1, .05, .03) if min(levels) <= t <= max(levels)]
                curve.set_xticks(ticks, [f"{t:g}" for t in ticks])
                curve.invert_xaxis()
            curve.grid(alpha=.25)
            curve.legend(fontsize=8, loc="upper left")
            fig.suptitle(f"{axis.capitalize()} sweep on train {args.sequence}/1.ppm: {frame['level']:.3g}\n"
                         "green = correct match, red = wrong; cyan = true outline, yellow dashed = RANSAC estimate",
                         fontsize=11)

        animation = FuncAnimation(fig, draw, frames=len(frames))
        path = args.output / f"sweep_{axis}.gif"
        path.parent.mkdir(parents=True, exist_ok=True)
        # Hold the last frame so the end state can be read.
        animation.save(path, writer=PillowWriter(fps=args.fps), dpi=args.dpi)
        draw(len(frames) - 1)
        fig.savefig(path.with_suffix(".png"), dpi=args.dpi)
        plt.close(fig)
        print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB) and its last frame {path.with_suffix('.png')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    matrix = sub.add_parser("matrix", help="Per-pair success/failure matrix from saved CSVs")
    matrix.add_argument("--split", choices=["train", "test"], default="test")
    sweep = sub.add_parser("sweep", help="Animated synthetic sweep with live matches")
    sweep.add_argument("--axis", nargs="+", choices=list(SWEEPS), default=["rotation", "tilt", "brightness"])
    sweep.add_argument("--sequence", default="i_ajuntament", help="Train sequence whose 1.ppm is swept")
    sweep.add_argument("--fps", type=float, default=3)
    sweep.add_argument("--dpi", type=int, default=55, help="Higher is sharper but makes larger GIFs")
    sweep.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    sweep.add_argument("--data", type=Path, help="Local dataset; otherwise local default or download")
    sweep.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    sweep.add_argument("--cache", type=Path, default=ROOT / "data/feature_cache")
    sweep.add_argument("--parameters", type=Path, default=ROOT / "configs/best_parameters")
    for p in (matrix, sweep):
        p.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.command == "sweep":
        from dataset_load import validate_splits
        train_ids, _ = validate_splits(get_data_root(args.data), "train")
        if args.sequence not in train_ids:
            parser.error("--sequence must be a train sequence (the test split is reserved for evaluate.py)")
    (plot_matrix if args.command == "matrix" else plot_sweeps)(args)


if __name__ == "__main__":
    main()
