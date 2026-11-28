"""Test-only A/B/C evaluation and shared matching/CSV/plot utilities."""
import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import time
import tempfile
import cv2
import numpy as np
from dataset_load import (ROOT, get_data_root, validate_splits, load_pairs, errors, score,
                          homography_error, error_auc)

MODULES = {"A": "method_A", "B": "method_B", "C": "method_C"}
FIELDS = (["sequence", "category", "k", "num_matches"] + [f"mma@{t}" for t in range(1, 11)]
          + ["num_inliers", "h_error", "h_error_norm"])
PARAMETER_FIELDS = ["method", "parameter", "value", "ransac_threshold", "selection_metric", "train_score",
                    "train_mma@3", "config_id", "train_manifest_id"]
SUMMARY_FIELDS = ["comparison", "metric", "value", "ci_low", "ci_high"]


def selection_metric(config):
    if config["homography"]["selection"] != "mean_auc":
        raise ValueError("Unsupported selection metric")
    return "mean_h_auc"


def auc_names(config):
    return [f"h_auc@{t}" for t in config["homography"]["auc_thresholds"]] + ["mean_h_auc"]


def summarize(rows, config):
    """Pair-set summary: homography AUCs (normalized corner error) over all pairs, plus
    mean MMA@3, match and RANSAC inlier counts."""
    thresholds = config["homography"]["auc_thresholds"]
    aucs = error_auc([row["h_error_norm"] for row in rows], thresholds)
    return {**{f"h_auc@{t}": auc for t, auc in zip(thresholds, aucs)},
            "mean_h_auc": float(np.mean(aucs)),
            "mma@3": float(np.mean([row["mma@3"] for row in rows])),
            "num_matches": float(np.mean([row["num_matches"] for row in rows])),
            "num_inliers": float(np.mean([row["num_inliers"] for row in rows]))}


def format_summary(summary):
    return " ".join(f"{key}={value:.4f}" if key.startswith(("h_auc", "mean_h_auc", "mma"))
                    else f"{key}={value:.0f}" for key, value in summary.items())


def bootstrap_aucs(results, thresholds, samples, seed=0):
    """Sequence-level bootstrap of homography AUCs.

    Pairs from one sequence are correlated, so whole sequences are resampled. All methods use
    the same resamples, which makes method differences paired. Returns, per method, an array
    of shape (samples, len(thresholds) + 1): the AUCs followed by their mean.
    """
    methods = list(results)
    sequences = sorted({row["sequence"] for row in results[methods[0]]})
    errs = {m: {s: [r["h_error_norm"] for r in rows if r["sequence"] == s] for s in sequences}
            for m, rows in results.items()}
    rng = np.random.default_rng(seed)
    draws = {m: np.empty((samples, len(thresholds) + 1)) for m in methods}
    for i in range(samples):
        pick = rng.integers(0, len(sequences), len(sequences))
        for m in methods:
            aucs = error_auc(np.concatenate([errs[m][sequences[j]] for j in pick]), thresholds)
            draws[m][i] = aucs + [np.mean(aucs)]
    return draws


def comparison_rows(results, config):
    """Per-method AUCs and pairwise AUC differences, each with a 95% bootstrap interval."""
    homography = config["homography"]
    names = auc_names(config)
    draws = bootstrap_aucs(results, homography["auc_thresholds"], homography["bootstrap_samples"])
    summaries = {m: summarize(rows, config) for m, rows in results.items()}
    out = []
    for m in results:
        for j, name in enumerate(names):
            low, high = np.percentile(draws[m][:, j], [2.5, 97.5])
            out.append({"comparison": m, "metric": name, "value": summaries[m][name],
                        "ci_low": low, "ci_high": high})
    methods = list(results)
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            for j, name in enumerate(names):
                low, high = np.percentile(draws[a][:, j] - draws[b][:, j], [2.5, 97.5])
                out.append({"comparison": f"{a}-{b}", "metric": name,
                            "value": summaries[a][name] - summaries[b][name], "ci_low": low, "ci_high": high})
    return out


def print_comparison(rows):
    print("Homography AUC (corner error at the normalized short side), 95% sequence-bootstrap CI:")
    for row in rows:
        difference = "-" in row["comparison"]
        flag, fmt = "", ".4f"
        if difference:
            flag = "  (CI excludes 0)" if row["ci_low"] > 0 or row["ci_high"] < 0 else "  (CI includes 0)"
            fmt = "+.4f"
        print(f"  {row['comparison']:>4} {row['metric']:<11} {row['value']:{fmt}} "
              f"[{row['ci_low']:{fmt}}, {row['ci_high']:{fmt}}]{flag}")


def build_backends(names, config, cache, device, method_configs=None):
    if not names or len(set(names)) != len(names):
        raise ValueError("Select each method at most once")
    backends = {}
    shared_sift = None
    for name in names:
        if name not in MODULES:
            raise ValueError(f"Unsupported method: {name}")
        module = importlib.import_module(MODULES[name])
        conf = (method_configs or {}).get(name, config)
        if name == "A":
            chosen = "cpu"
        else:
            import torch
            torch.set_num_threads(config["opencv_threads"])
            chosen = module.resolve_device(device)
        extractor, matcher = module.build_model(chosen, conf, cache)
        if name in {"A", "B"}:
            if shared_sift is None:
                shared_sift = extractor
            else:
                extractor = shared_sift
        backends[name] = module, extractor, matcher, chosen
    return backends


def match_points(backend, image0, image1):
    module, extractor, matcher, device = backend
    p0, p1 = module.match(extractor, matcher, image0, image1, device)
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    if p0.ndim != 2 or p0.shape[1:] != (2,) or p1.shape != p0.shape:
        raise ValueError("match() must return two equally sized (N,2) point arrays")
    if not np.isfinite(p0).all() or not np.isfinite(p1).all():
        raise ValueError("Non-finite match coordinates")
    return p0, p1


def config_id(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def read_results(path):
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Unexpected CSV columns in {path}; expected {FIELDS}")
        rows = list(reader)
    for row in rows:
        for key in ("k", "num_matches", "num_inliers"):
            row[key] = int(row[key])
        for t in range(1, 11):
            row[f"mma@{t}"] = float(row[f"mma@{t}"])
        row["h_error"] = float(row["h_error"])
        row["h_error_norm"] = float(row["h_error_norm"])
    return rows


def write_csv(path, rows, fields):
    """Write C-compatible columns; replace an existing CSV only after writing succeeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                         dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: row[key] for key in fields} for row in rows)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_results(path, rows):
    write_csv(path, rows, FIELDS)


def validate_config(config, methods):
    if (config["thresholds"] != list(range(1, 11)) or config["pixel_coordinates"] != "resized"
            or config["zero_matches"] != "zero" or config["threshold_comparison"] != "strict_less_than"):
        raise ValueError("Unsupported scoring configuration")
    if config["max_side"] <= 0 or config["max_keypoints"] <= 0 or not 0 < config["ratio"] < 1:
        raise ValueError("Invalid feature configuration")
    if "B" in methods and config["descriptor_normalization"] != "rootsift":
        raise ValueError("A/B must share RootSIFT features for pretrained LightGlue")
    homography = config["homography"]
    auc_thresholds = homography["auc_thresholds"]
    ransac_candidates = homography["ransac_threshold_candidates"]
    if (homography["estimator"] != "opencv_ransac" or homography["selection"] != "mean_auc"
            or not homography["normalized_short_side"] > 0
            or not homography["ransac_reproj_threshold"] > 0
            or not ransac_candidates or ransac_candidates != sorted(set(ransac_candidates))
            or ransac_candidates[0] <= 0
            or not isinstance(homography["max_iters"], int) or homography["max_iters"] <= 0
            or not 0 < homography["confidence"] < 1
            or not auc_thresholds or auc_thresholds != sorted(set(auc_thresholds))
            or auc_thresholds[0] <= 0
            or not isinstance(homography["bootstrap_samples"], int) or homography["bootstrap_samples"] <= 0):
        raise ValueError("Invalid homography/RANSAC configuration")


def train_manifest_id():
    # Normalize line endings so a Windows (CRLF) checkout hashes the same as macOS/Linux (LF).
    content = (ROOT / "splits/hpatches_train.txt").read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def load_best_config(method, config, parameters):
    path = Path(parameters) / f"{method}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing best parameters: {path}. Run python scripts/train.py --methods {method}, or use --use-defaults explicitly.")
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != PARAMETER_FIELDS:
            raise ValueError(f"Invalid parameter columns: {path}")
        rows = list(reader)
    if len(rows) != 1:
        raise ValueError(f"Expected one best-parameter record: {path}")
    row = rows[0]
    parameter = "ratio" if method == "A" else "filter_threshold"
    if (row["method"] != method or row["parameter"] != parameter
            or row["selection_metric"] != selection_metric(config)
            or row["config_id"] != config_id(config) or row["train_manifest_id"] != train_manifest_id()):
        raise ValueError(f"Saved parameters do not match current configuration/train manifest: {path}. Rerun train.py.")
    value, train_score, accuracy = float(row["value"]), float(row["train_score"]), float(row["train_mma@3"])
    ransac = float(row["ransac_threshold"])
    if (not np.isfinite(value) or not 0 < value < 1
            or ransac not in config["homography"]["ransac_threshold_candidates"]
            or not all(np.isfinite(x) and 0 <= x <= 1 for x in (train_score, accuracy))):
        raise ValueError(f"Invalid best-parameter values: {path}")
    print(f"{method}: saved {parameter}={value}, RANSAC threshold={ransac}px, "
          f"train {row['selection_metric']}={train_score:.6f}, train MMA@3={accuracy:.6f}")
    return {**config, parameter: value, "homography": {**config["homography"], "ransac_reproj_threshold": ransac}}


def match_pairs(name, config, data, ids, cache, device):
    """Run one matcher over the split and keep the matches, so RANSAC scoring can reuse them."""
    cv2.setNumThreads(config["opencv_threads"])
    cv2.setRNGSeed(0)
    backend = build_backends([name], config, cache, device)[name]
    matched = []
    started = time.perf_counter()
    for i, sequence in enumerate(ids):
        for k in range(2, 7):
            image0, image1, H = load_pairs(data / sequence, k, config["max_side"])
            p0, p1 = match_points(backend, image0, image1)
            err = errors(H, p0, p1)
            matched.append({"sequence": sequence,
                            "category": "illumination" if sequence.startswith("i_") else "viewpoint",
                            "k": k, "num_matches": len(p0),
                            **{f"mma@{t}": score(err, t) for t in range(1, 11)},
                            "p0": p0, "p1": p1, "H": H, "shape": image0.shape[:2]})
        if hasattr(backend[1], "clear_memory"):
            backend[1].clear_memory()
        print(f"{name} [{i+1}/{len(ids)}] {sequence} {time.perf_counter()-started:.1f}s", flush=True)
    return matched


def score_pairs(matched, homography, ransac_threshold=None):
    """Add RANSAC homography results to matched pairs.

    The RANSAC threshold and the reported h_error_norm are in pixels at a normalized image
    short side (normalized_short_side, 480 as in LightGlue's HPatches protocol), so they mean
    the same thing for every sequence regardless of its image size. h_error keeps the raw
    corner error in pixels of the resized images.
    """
    threshold = homography["ransac_reproj_threshold"] if ransac_threshold is None else ransac_threshold
    rows = []
    for pair in matched:
        scale = homography["normalized_short_side"] / min(pair["shape"])
        h_error, num_inliers = homography_error(pair["H"], pair["p0"], pair["p1"], pair["shape"],
                                                threshold / scale, homography["max_iters"],
                                                homography["confidence"])
        rows.append({**{key: pair[key] for key in FIELDS if key in pair},
                     "num_inliers": num_inliers, "h_error": h_error, "h_error_norm": h_error * scale})
    return rows


def run_pairs(name, config, data, ids, cache, device):
    """Common pair runner; callers supply their validated, fixed split IDs."""
    rows = score_pairs(match_pairs(name, config, data, ids, cache, device), config["homography"])
    validate_results({name: rows})
    return rows


def evaluate(args):
    config = json.loads(args.config.read_text())
    validate_config(config, args.methods)
    data = get_data_root(args.data)
    ids, _ = validate_splits(data, "test")
    # Load all requested settings before beginning model inference.
    settings = {name: dict(config) if args.use_defaults else load_best_config(name, config, args.parameters)
                for name in args.methods}
    print(f"test only: {len(ids)} sequences / {len(ids)*5} pairs per method")
    paths, results = {}, {}
    for name in args.methods:
        rows = run_pairs(name, settings[name], data, ids, args.cache, args.device)
        paths[name] = args.output / f"test_{name}.csv"
        write_results(paths[name], rows)
        results[name] = rows
        print(f"{name} test: {format_summary(summarize(rows, config))}")
        print(f"Saved {paths[name]}")
    # The summary covers the methods evaluated in this run.
    summary = comparison_rows(results, config)
    summary_path = args.output / "test_summary.csv"
    write_csv(summary_path, summary, SUMMARY_FIELDS)
    print_comparison(summary)
    print(f"Saved {summary_path}")
    return paths


def main(default_methods=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=list(MODULES), default=default_methods or list(MODULES))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--data", type=Path, help="Local dataset; otherwise local default or download")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/feature_cache")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--parameters", type=Path, default=ROOT / "configs/best_parameters")
    parser.add_argument("--use-defaults", action="store_true", help="Explicitly use the base configuration instead of saved train parameters")
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error("Duplicate methods")
    evaluate(args)


LABELS={'A':'SIFT + ratio test','B':'SIFT + LightGlue','C':'SuperPoint + LightGlue'}
COLORS={'A':'#2463a6','B':'#299451','C':'#d87920'}


def validate_results(results):
    if not results:raise ValueError('No results to plot')
    expected=None
    for method,rows in results.items():
        if method not in LABELS or not rows:raise ValueError(f'Unsupported or empty method: {method}')
        keys=set()
        for row in rows:
            key=(row['sequence'],int(row['k']))
            if key in keys:raise ValueError(f'Duplicate pair for {method}: {key}')
            keys.add(key)
            category='illumination' if row['sequence'].startswith('i_') else 'viewpoint'
            if row['category'] != category or int(row['k']) not in range(2,7):
                raise ValueError(f'Invalid category/pair: {key}')
            if row['num_matches'] < 0:raise ValueError('Negative match count')
            values=[float(row[f'mma@{t}']) for t in range(1,11)]
            if not all(np.isfinite(v) and 0<=v<=1 for v in values) or values != sorted(values):
                raise ValueError('MMA must be finite, within [0,1], and monotone')
            if not 0 <= row['num_inliers'] <= row['num_matches']:
                raise ValueError('RANSAC inliers must be between 0 and the match count')
            for key in ('h_error','h_error_norm'):
                if np.isnan(row[key]) or row[key] < 0:
                    raise ValueError('Homography error must be non-negative (inf marks a failed estimate)')
            if np.isinf(row['h_error']) != np.isinf(row['h_error_norm']):
                raise ValueError('Raw and normalized homography errors disagree on failure')
        if expected is not None and keys != expected:
            raise ValueError('Cannot compare methods evaluated on different image pairs')
        expected=keys


def plot_results(results, figure=None, split="test", auc_thresholds=(1, 3, 5), bootstrap_samples=1000,
                 normalized_short_side=480):
    """Primary panels: RANSAC homography accuracy and AUC with 95% sequence-bootstrap CIs.
    Diagnostic panels: MMA by pair index, MMA by threshold, matches vs RANSAC inliers."""
    import matplotlib.pyplot as plt
    validate_results(results)
    methods=[m for m in LABELS if m in results]
    auc_thresholds=list(auc_thresholds)
    fig,axes=plt.subplots(5,2,figsize=(12,19))
    width=.8/len(methods)
    for j,category in enumerate(['illumination','viewpoint']):
        subs={m:[r for r in results[m] if r['category']==category] for m in methods}
        if not subs[methods[0]]:continue
        draws=bootstrap_aucs(subs,auc_thresholds,bootstrap_samples)
        for i,method in enumerate(methods):
            sub=subs[method]
            h_errors=np.array([r['h_error_norm'] for r in sub],dtype=float)
            aucs=np.array(error_auc(h_errors,auc_thresholds))
            axes[0,j].plot(range(1,11),[np.mean(h_errors<t) for t in range(1,11)],'o-',color=COLORS[method],
                           label=f'{method}: {LABELS[method]}')
            low,high=np.percentile(draws[method][:,:len(auc_thresholds)],[2.5,97.5],axis=0)
            x=np.arange(len(auc_thresholds))+(i-(len(methods)-1)/2)*width
            bars=axes[1,j].bar(x,aucs,width,color=COLORS[method],label=method,capsize=3,
                               yerr=[np.maximum(aucs-low,0),np.maximum(high-aucs,0)])
            axes[1,j].bar_label(bars,fmt='%.3f',padding=2,fontsize=7,label_type='center',color='white')
            ks=sorted(set(int(r['k']) for r in sub))
            mean3=np.mean([r['mma@3'] for r in sub])
            axes[2,j].plot(ks,[np.mean([r['mma@3'] for r in sub if int(r['k'])==k]) for k in ks],
                           'o-',color=COLORS[method],label=f'{method} (mean {mean3:.4f})')
            axes[3,j].plot(range(1,11),[np.mean([r[f'mma@{t}'] for r in sub]) for t in range(1,11)],
                           'o-',color=COLORS[method],label=method)
            matches=np.mean([r['num_matches'] for r in sub]);inliers=np.mean([r['num_inliers'] for r in sub])
            axes[4,j].bar(method,matches,color=COLORS[method],alpha=.35,width=.55)
            bar=axes[4,j].bar(method,inliers,color=COLORS[method],width=.55)
            axes[4,j].text(i,matches,f'{matches:.0f}',ha='center',va='bottom',fontsize=9)
            axes[4,j].bar_label(bar,fmt='%.0f',label_type='center',color='white',fontsize=9)
        unit=f'px @ {normalized_short_side}px short side'
        axes[0,j].set(title=category.capitalize(),xlabel=f'Mean corner error threshold ({unit})',ylim=(0,1))
        axes[1,j].set(xticks=range(len(auc_thresholds)),xticklabels=[f'AUC@{t}px' for t in auc_thresholds],ylim=(0,1))
        axes[2,j].set(xlabel='Target image index k (pair 1 -> k)',xticks=range(2,7),ylim=(0,1))
        axes[3,j].set(xlabel='Match reprojection threshold (resized-image pixels)',ylim=(0,1))
        axes[4,j].set(xlabel='Method (light: returned matches, solid: RANSAC inliers)')
        axes[4,j].margins(y=.15)
        for row in (0,1,2):axes[row,j].legend(fontsize=8)
    axes[0,0].set_ylabel('Homography accuracy (RANSAC)');axes[1,0].set_ylabel('Homography AUC (95% CI)')
    axes[2,0].set_ylabel('MMA@3px');axes[3,0].set_ylabel('MMA');axes[4,0].set_ylabel('Mean count per pair')
    for ax in axes.flat:ax.grid(axis='y',alpha=.25)
    pairs=len(next(iter(results.values())))
    fig.suptitle(f'HPatches {split} | {" / ".join(methods)} | {pairs} pairs per method',fontsize=15)
    fig.tight_layout(rect=(0,0,1,.97))
    if figure is not None:
        fig.savefig(figure,dpi=160)
        plt.close(fig)
    return fig



if __name__ == "__main__":
    main()
