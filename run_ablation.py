import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import KittiFlow

from run_kitti_evaluation import resize_prediction_to_original
from src.flow_model import RaftSmallEstimator
from src.keypoint_refinement import refine_flow_with_keypoints
from src.metrics import keypoint_mask, summarize_region


CONFIGS = [
    {"name": "baseline_raft", "refine": False},
    {"name": "fb_0.5", "fb_threshold": 0.5, "radius": 7, "strength": 0.75},
    {"name": "fb_1.5_default", "fb_threshold": 1.5, "radius": 7, "strength": 0.75},
    {"name": "fb_3.0", "fb_threshold": 3.0, "radius": 7, "strength": 0.75},
    {"name": "radius_3", "fb_threshold": 1.5, "radius": 3, "strength": 0.75},
    {"name": "radius_11", "fb_threshold": 1.5, "radius": 11, "strength": 0.75},
    {"name": "strength_0.25", "fb_threshold": 1.5, "radius": 7, "strength": 0.25},
    {"name": "strength_0.50", "fb_threshold": 1.5, "radius": 7, "strength": 0.50},
    {"name": "strength_1.00", "fb_threshold": 1.5, "radius": 7, "strength": 1.00},
]


def summarize(rows: list[dict], indices: range) -> dict:
    selected = [r for r in rows if r["sample"] in indices]
    result = {}
    for config in CONFIGS:
        name = config["name"]
        count = sum(r["orb_count"] for r in selected)
        epe = sum(r["orb_count"] * r[f"{name}_epe"] for r in selected) / count
        fl = sum(r["orb_count"] * r[f"{name}_fl"] for r in selected) / count
        reliable = float(np.mean([r[f"{name}_reliable"] for r in selected])) if name != "baseline_raft" else None
        result[name] = {"orb_count": count, "orb_epe": epe, "orb_fl_all_percent": fl,
                        "mean_reliable_points": reliable}
    baseline = result["baseline_raft"]
    for values in result.values():
        values["epe_change_percent_vs_raft"] = 100 * (values["orb_epe"] - baseline["orb_epe"]) / baseline["orb_epe"]
        values["fl_change_points_vs_raft"] = values["orb_fl_all_percent"] - baseline["orb_fl_all_percent"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="One-factor-at-a-time keypoint-refinement ablation")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/ablation_50"))
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--split", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=192)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = KittiFlow(args.root, split="train")
    count = min(args.samples, len(dataset))
    split = min(args.split, count)
    estimator = RaftSmallEstimator()
    rows = []

    for index in range(count):
        print(f"Ablation sample {index + 1}/{count}")
        image1, image2, gt_chw, valid = dataset[index]
        frame1 = cv2.cvtColor(np.asarray(image1), cv2.COLOR_RGB2BGR)
        frame2 = cv2.cvtColor(np.asarray(image2), cv2.COLOR_RGB2BGR)
        h, w = frame1.shape[:2]
        small1 = cv2.resize(frame1, (args.width, args.height), interpolation=cv2.INTER_AREA)
        small2 = cv2.resize(frame2, (args.width, args.height), interpolation=cv2.INTER_AREA)
        raft = resize_prediction_to_original(estimator.predict(small1, small2), w, h)
        gt = np.asarray(gt_chw).transpose(1, 2, 0)
        valid = np.asarray(valid, dtype=bool)
        orb = keypoint_mask(frame1, valid)
        row = {"sample": index, "partition": "development" if index < split else "holdout",
               "orb_count": int(orb.sum())}
        for config in CONFIGS:
            name = config["name"]
            if not config.get("refine", True):
                flow, reliable_count = raft, 0
            else:
                flow, points, _ = refine_flow_with_keypoints(
                    frame1, frame2, raft, fb_threshold=config["fb_threshold"],
                    radius=config["radius"], strength=config["strength"]
                )
                reliable_count = len(points)
            stats = summarize_region(flow, gt, orb)
            row[f"{name}_epe"] = stats["epe_mean"]
            row[f"{name}_fl"] = stats["fl_all_percent"]
            row[f"{name}_reliable"] = reliable_count
        rows.append(row)

    with (args.output / "ablation_per_sample.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "method": "one-factor-at-a-time around fb=1.5, radius=7, strength=0.75",
        "development_samples": [0, split - 1],
        "holdout_samples": [split, count - 1],
        "development": summarize(rows, range(0, split)),
        "holdout": summarize(rows, range(split, count)),
        "all": summarize(rows, range(0, count)),
    }
    (args.output / "ablation_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    names = [c["name"] for c in CONFIGS]
    dev = [report["development"][n]["orb_epe"] for n in names]
    holdout = [report["holdout"][n]["orb_epe"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x, dev, "o-", label="Development (0-29)")
    ax.plot(x, holdout, "s-", label="Holdout (30-49)")
    ax.set_xticks(x, names, rotation=35, ha="right")
    ax.set_ylabel("ORB-region EPE (pixels)")
    ax.set_title("Keypoint refinement parameter ablation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "ablation_orb_epe.png", dpi=180)
    plt.close(fig)
    print(f"Ablation saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
