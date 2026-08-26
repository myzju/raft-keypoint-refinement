import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import KittiFlow

from src.flow_model import RaftSmallEstimator, flow_to_bgr
from src.io_utils import write_image
from src.metrics import edge_mask, endpoint_error, keypoint_mask, summarize_region


def resize_prediction_to_original(flow: np.ndarray, width: int, height: int) -> np.ndarray:
    source_height, source_width = flow.shape[:2]
    resized = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
    resized[..., 0] *= width / source_width
    resized[..., 1] *= height / source_height
    return resized


def error_heatmap(epe: np.ndarray, valid: np.ndarray) -> np.ndarray:
    clipped = np.clip(epe, 0, 10)
    normalized = (clipped / 10 * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    heatmap[~valid] = 0
    return heatmap


def evaluate_sample(
    estimator: RaftSmallEstimator,
    dataset: KittiFlow,
    index: int,
    output_root: Path,
    input_width: int,
    input_height: int,
) -> dict[str, float | int | str | None]:
    image1_pil, image2_pil, gt_chw, valid = dataset[index]
    frame1 = cv2.cvtColor(np.asarray(image1_pil), cv2.COLOR_RGB2BGR)
    frame2 = cv2.cvtColor(np.asarray(image2_pil), cv2.COLOR_RGB2BGR)
    original_height, original_width = frame1.shape[:2]
    small1 = cv2.resize(frame1, (input_width, input_height), interpolation=cv2.INTER_AREA)
    small2 = cv2.resize(frame2, (input_width, input_height), interpolation=cv2.INTER_AREA)
    prediction_small = estimator.predict(small1, small2)
    prediction = resize_prediction_to_original(prediction_small, original_width, original_height)
    ground_truth = np.asarray(gt_chw).transpose(1, 2, 0)
    valid = np.asarray(valid, dtype=bool)

    orb_region = keypoint_mask(frame1, valid)
    edges_region = edge_mask(frame1, valid)
    all_stats = summarize_region(prediction, ground_truth, valid)
    orb_stats = summarize_region(prediction, ground_truth, orb_region)
    edge_stats = summarize_region(prediction, ground_truth, edges_region)
    epe = endpoint_error(prediction, ground_truth)

    sample_dir = output_root / f"sample_{index:03d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    write_image(sample_dir / "01_frame1.png", frame1)
    write_image(sample_dir / "02_frame2.png", frame2)
    write_image(sample_dir / "03_predicted_flow.png", flow_to_bgr(prediction))
    write_image(sample_dir / "04_ground_truth_flow.png", flow_to_bgr(ground_truth))
    write_image(sample_dir / "05_epe_heatmap_0_to_10px.png", error_heatmap(epe, valid))
    overlay = frame1.copy()
    overlay[orb_region] = (0, 255, 255)
    write_image(sample_dir / "06_valid_orb_points.png", overlay)

    row: dict[str, float | int | str | None] = {"sample": index}
    for prefix, stats in (("all", all_stats), ("orb", orb_stats), ("edge", edge_stats)):
        for key, value in stats.items():
            row[f"{prefix}_{key}"] = value
    (sample_dir / "metrics.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    return row


def aggregate(rows: list[dict[str, float | int | str | None]], output: Path) -> None:
    with (output / "kitti_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = ["All valid pixels", "ORB keypoints", "Image edges"]
    prefixes = ["all", "orb", "edge"]
    summary: dict[str, dict[str, float | int | None]] = {}
    means: list[float] = []
    for prefix in prefixes:
        usable = [row for row in rows if int(row[f"{prefix}_count"]) > 0]
        total_count = sum(int(row[f"{prefix}_count"]) for row in usable)
        if total_count == 0:
            summary[prefix] = {"count": 0, "epe_mean_weighted": None, "fl_all_percent_weighted": None}
            means.append(np.nan)
            continue
        weighted_epe = sum(
            int(row[f"{prefix}_count"]) * float(row[f"{prefix}_epe_mean"]) for row in usable
        ) / total_count
        weighted_fl = sum(
            int(row[f"{prefix}_count"]) * float(row[f"{prefix}_fl_all_percent"]) for row in usable
        ) / total_count
        summary[prefix] = {
            "count": total_count,
            "epe_mean_weighted": weighted_epe,
            "fl_all_percent_weighted": weighted_fl,
        }
        means.append(weighted_epe)
    (output / "kitti_summary.json").write_text(
        json.dumps({"samples": len(rows), "regions": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    figure, axis = plt.subplots(figsize=(7.5, 4.2))
    bars = axis.bar(labels, means, color=["#4C78A8", "#F58518", "#54A24B"])
    axis.set_ylabel("Mean endpoint error (pixels)")
    axis.set_title(f"RAFT-Small on KITTI ({len(rows)} samples, pixel-weighted)")
    axis.bar_label(bars, fmt="%.2f")
    figure.tight_layout()
    figure.savefig(output / "kitti_region_epe_comparison.png", dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAFT-Small at all pixels and ORB points on KITTI")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/kitti"))
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=192)
    args = parser.parse_args()
    expected = args.root / "KittiFlow" / "training"
    if not expected.exists():
        raise FileNotFoundError(
            "KITTI data not found. Expected data/KittiFlow/training/image_2 and flow_occ. "
            "Download the KITTI 2015 scene-flow training package from the official website first."
        )
    dataset = KittiFlow(args.root, split="train")
    count = min(args.samples, len(dataset))
    args.output.mkdir(parents=True, exist_ok=True)
    estimator = RaftSmallEstimator()
    rows = []
    for index in range(count):
        print(f"Evaluating KITTI sample {index + 1}/{count}")
        rows.append(evaluate_sample(estimator, dataset, index, args.output, args.width, args.height))
    aggregate(rows, args.output)
    print(f"KITTI evaluation saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
