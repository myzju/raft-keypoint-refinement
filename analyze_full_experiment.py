import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REGIONS = ("all", "orb", "edge")


def bootstrap_paired_change(
    baseline: np.ndarray, refined: np.ndarray, rng: np.random.Generator, repeats: int = 10000
) -> dict[str, float]:
    changes = refined - baseline
    indices = rng.integers(0, len(changes), size=(repeats, len(changes)))
    bootstrap_means = changes[indices].mean(axis=1)
    low, high = np.percentile(bootstrap_means, [2.5, 97.5])
    return {
        "mean_per_image_change_px": float(changes.mean()),
        "median_per_image_change_px": float(np.median(changes)),
        "bootstrap_95ci_low_px": float(low),
        "bootstrap_95ci_high_px": float(high),
        "improved_images": int((changes < 0).sum()),
        "unchanged_images": int((changes == 0).sum()),
        "worsened_images": int((changes > 0).sum()),
        "improved_fraction": float((changes < 0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired statistics for the full KITTI comparison")
    parser.add_argument("--input", type=Path, default=Path("outputs/keypoint_optimized_200/comparison.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/keypoint_optimized_200"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.input.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rng = np.random.default_rng(42)
    report = {"samples": len(rows), "bootstrap_repeats": 10000, "regions": {}}
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, region in zip(axes, REGIONS):
        baseline = np.array([float(r[f"raft_{region}_epe_mean"]) for r in rows])
        refined = np.array([float(r[f"refined_{region}_epe_mean"]) for r in rows])
        stats = bootstrap_paired_change(baseline, refined, rng)
        report["regions"][region] = stats
        changes = refined - baseline
        axis.hist(changes, bins=24, color="#4C78A8", alpha=0.85)
        axis.axvline(0, color="black", linewidth=1)
        axis.axvline(changes.mean(), color="#E45756", linestyle="--", linewidth=1.5)
        axis.set_title(region.upper())
        axis.set_xlabel("Refined EPE - RAFT EPE (px)")
        axis.set_ylabel("Images")
    figure.suptitle("Per-image paired EPE changes on 200 KITTI samples")
    figure.tight_layout()
    figure.savefig(args.output / "paired_epe_change_histograms.png", dpi=180)
    plt.close(figure)
    (args.output / "paired_statistics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
