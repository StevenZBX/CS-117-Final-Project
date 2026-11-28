"""Select A/B/C matching parameters on the 96 train sequences only.

This is parameter search for pretrained methods, not neural-weight training.
"""
import argparse
import json
from pathlib import Path
from dataset_load import ROOT, get_data_root, validate_splits
from evaluate import (MODULES, PARAMETER_FIELDS, config_id, train_manifest_id, selection_metric,
                      summarize, format_summary, validate_config, validate_results, match_pairs,
                      score_pairs, write_results, write_csv)

CANDIDATES = {"A": (0.7, 0.8, 0.9), "B": (0.1, 0.2, 0.3), "C": (0.1, 0.2, 0.3)}


def train(args):
    config = json.loads(args.config.read_text())
    validate_config(config, args.methods)
    data = get_data_root(args.data)
    ids, _ = validate_splits(data, "train")
    manifest_id = train_manifest_id()
    metric = selection_metric(config)
    homography = config["homography"]
    ransac_candidates = homography["ransac_threshold_candidates"]
    print(f"train only: {len(ids)} sequences / {len(ids)*5} pairs per candidate; selecting by {metric} "
          f"(mean RANSAC homography AUC@{'/'.join(map(str, homography['auc_thresholds']))}px "
          f"at a {homography['normalized_short_side']}px short side)")
    saved = {}
    for name in args.methods:
        parameter = "ratio" if name == "A" else "filter_threshold"
        best = None
        for value in CANDIDATES[name]:
            print(f"{name}: matching with {parameter}={value}", flush=True)
            # Match once per matcher setting; every RANSAC threshold reuses these matches.
            matched = match_pairs(name, {**config, parameter: value}, data, ids, args.cache, args.device)
            for ransac in ransac_candidates:
                rows = score_pairs(matched, homography, ransac)
                validate_results({name: rows})
                candidate_path = (ROOT / "data/train_candidates" / manifest_id[:16] / config_id(config) / name
                                  / f"{value}_ransac{ransac}.csv")
                write_results(candidate_path, rows)
                summary = summarize(rows, config)
                print(f"{name}: {parameter}={value} ransac={ransac}px -> {format_summary(summary)}", flush=True)
                # Strict improvement means ties retain the first candidate.
                if best is None or summary[metric] > best[0][metric]:
                    best = summary, value, ransac, rows
        summary, value, ransac, rows = best
        result_path = args.output / f"train_{name}.csv"
        parameter_path = args.parameters / f"{name}.csv"
        write_results(result_path, rows)
        write_csv(parameter_path, [{"method": name, "parameter": parameter, "value": value,
                                   "ransac_threshold": ransac, "selection_metric": metric,
                                   "train_score": summary[metric], "train_mma@3": summary["mma@3"],
                                   "config_id": config_id(config), "train_manifest_id": manifest_id}],
                  PARAMETER_FIELDS)
        saved[name] = parameter_path
        boundary = [label for label, chosen, grid in ((parameter, value, CANDIDATES[name]),
                                                       ("ransac", ransac, ransac_candidates))
                    if chosen in (grid[0], grid[-1])]
        print(f"{name}: best {parameter}={value}, ransac={ransac}px, train {metric}={summary[metric]:.6f}, "
              f"train MMA@3={summary['mma@3']:.6f}; saved {parameter_path}"
              + (f"  [note: {', '.join(boundary)} at the edge of its candidate grid]" if boundary else ""))
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=list(MODULES), default=list(MODULES))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--data", type=Path, help="Local dataset; otherwise local default or download")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/feature_cache")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--parameters", type=Path, default=ROOT / "configs/best_parameters")
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error("Duplicate methods")
    train(args)


if __name__ == "__main__":
    main()
