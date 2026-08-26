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
from src.metrics import edge_mask, keypoint_mask, summarize_region


def weighted(rows: list[dict], method: str, region: str, metric: str) -> float:
    usable = [r for r in rows if r[f"{region}_count"] > 0]
    count = sum(r[f"{region}_count"] for r in usable)
    return sum(r[f"{region}_count"] * r[f"{method}_{region}_{metric}"] for r in usable) / count


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare RAFT with a reliable-keypoint local refinement")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/keypoint_comparison_50"))
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--fb-threshold", type=float, default=1.5)
    parser.add_argument("--radius", type=int, default=7)
    parser.add_argument("--strength", type=float, default=0.75)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = KittiFlow(args.root, split="train")
    estimator = RaftSmallEstimator()
    rows = []
    for index in range(min(args.samples, len(dataset))):
        print(f"Comparing KITTI sample {index + 1}/{min(args.samples, len(dataset))}")
        image1, image2, gt_chw, valid = dataset[index]
        frame1 = cv2.cvtColor(np.asarray(image1), cv2.COLOR_RGB2BGR)
        frame2 = cv2.cvtColor(np.asarray(image2), cv2.COLOR_RGB2BGR)
        h, w = frame1.shape[:2]
        small1 = cv2.resize(frame1, (args.width, args.height), interpolation=cv2.INTER_AREA)
        small2 = cv2.resize(frame2, (args.width, args.height), interpolation=cv2.INTER_AREA)
        raft = resize_prediction_to_original(estimator.predict(small1, small2), w, h)
        refined, reliable_points, _ = refine_flow_with_keypoints(
            frame1,
            frame2,
            raft,
            fb_threshold=args.fb_threshold,
            radius=args.radius,
            strength=args.strength,
        )
        gt = np.asarray(gt_chw).transpose(1, 2, 0)
        valid = np.asarray(valid, dtype=bool)
        regions = {"all": valid, "orb": keypoint_mask(frame1, valid), "edge": edge_mask(frame1, valid)}
        row = {"sample": index, "reliable_lk_points": len(reliable_points)}
        for region, mask in regions.items():
            row[f"{region}_count"] = int(mask.sum())
            for method, flow in (("raft", raft), ("refined", refined)):
                stats = summarize_region(flow, gt, mask)
                row[f"{method}_{region}_epe_mean"] = stats["epe_mean"]
                row[f"{method}_{region}_fl_all_percent"] = stats["fl_all_percent"]
        rows.append(row)

    with (args.output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "samples": len(rows),
        "parameters": {
            "fb_threshold": args.fb_threshold,
            "radius": args.radius,
            "strength": args.strength,
        },
        "regions": {},
    }
    for region in ("all", "orb", "edge"):
        baseline = weighted(rows, "raft", region, "epe_mean")
        refined = weighted(rows, "refined", region, "epe_mean")
        baseline_fl = weighted(rows, "raft", region, "fl_all_percent")
        refined_fl = weighted(rows, "refined", region, "fl_all_percent")
        summary["regions"][region] = {
            "count": sum(r[f"{region}_count"] for r in rows),
            "raft_epe": baseline,
            "refined_epe": refined,
            "epe_change_percent": 100 * (refined - baseline) / baseline,
            "raft_fl_all_percent": baseline_fl,
            "refined_fl_all_percent": refined_fl,
            "fl_change_points": refined_fl - baseline_fl,
        }
    summary["mean_reliable_lk_points_per_image"] = float(np.mean([r["reliable_lk_points"] for r in rows]))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    labels = ["All pixels", "ORB points", "Edges"]
    raft_values = [summary["regions"][r]["raft_epe"] for r in ("all", "orb", "edge")]
    refined_values = [summary["regions"][r]["refined_epe"] for r in ("all", "orb", "edge")]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.18, raft_values, 0.36, label="RAFT-Small")
    ax.bar(x + 0.18, refined_values, 0.36, label="RAFT + keypoint refinement")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean endpoint error (pixels)")
    ax.set_title(f"Keypoint refinement comparison ({len(rows)} KITTI samples)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "epe_comparison.png", dpi=180)
    plt.close(fig)
    print(f"Comparison saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
