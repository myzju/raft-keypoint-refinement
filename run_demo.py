import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.flow_model import RaftSmallEstimator, flow_to_bgr
from src.io_utils import read_image, write_image
from src.keypoints import detect_orb, sample_flow, track_lk
from src.visualization import draw_comparison, draw_flow_arrows, draw_keypoints, make_summary


def process_pair(
    estimator: RaftSmallEstimator,
    frame1_path: Path,
    frame2_path: Path,
    output_dir: Path,
    width: int,
    height: int,
) -> dict[str, float | int | str]:
    frame1 = cv2.resize(read_image(frame1_path), (width, height), interpolation=cv2.INTER_AREA)
    frame2 = cv2.resize(read_image(frame2_path), (width, height), interpolation=cv2.INTER_AREA)
    flow = estimator.predict(frame1, frame2)
    flow_image = flow_to_bgr(flow)

    keypoints, points = detect_orb(frame1)
    raft_vectors = sample_flow(flow, points)
    lk_points, lk_valid = track_lk(frame1, frame2, points)
    inside = (
        (points[:, 0] + raft_vectors[:, 0] >= 0)
        & (points[:, 0] + raft_vectors[:, 0] < width)
        & (points[:, 1] + raft_vectors[:, 1] >= 0)
        & (points[:, 1] + raft_vectors[:, 1] < height)
    )
    valid = lk_valid & inside
    lk_vectors = lk_points - points
    disagreement = np.linalg.norm(raft_vectors[valid] - lk_vectors[valid], axis=1)
    all_magnitude = np.linalg.norm(flow, axis=2)
    key_magnitude = np.linalg.norm(raft_vectors, axis=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_image(output_dir / "01_frame1.png", frame1)
    write_image(output_dir / "02_frame2.png", frame2)
    write_image(output_dir / "03_dense_flow.png", flow_image)
    keypoint_image = draw_keypoints(frame1, keypoints)
    arrow_image = draw_flow_arrows(frame1, points, raft_vectors, (0, 0, 255))
    comparison = draw_comparison(frame1, points, raft_vectors, lk_points, valid)
    write_image(output_dir / "04_orb_keypoints.png", keypoint_image)
    write_image(output_dir / "05_raft_keypoint_arrows.png", arrow_image)
    write_image(output_dir / "06_raft_vs_lk.png", comparison)
    summary = make_summary(
        [frame1, flow_image, arrow_image, comparison],
        ["Frame 1", "RAFT dense flow", "RAFT at ORB points", "RAFT red | LK green"],
    )
    write_image(output_dir / "00_summary.png", summary)

    difference_mean = float(disagreement.mean()) if disagreement.size else None
    difference_median = float(np.median(disagreement)) if disagreement.size else None
    stats: dict[str, float | int | str | None] = {
        "pair": output_dir.name,
        "width": width,
        "height": height,
        "orb_keypoints": len(points),
        "valid_lk_points": int(valid.sum()),
        "lk_valid_rate": float(valid.mean()),
        "full_flow_mean_px": float(all_magnitude.mean()),
        "full_flow_median_px": float(np.median(all_magnitude)),
        "keypoint_flow_mean_px": float(key_magnitude.mean()),
        "keypoint_flow_median_px": float(np.median(key_magnitude)),
        "raft_lk_difference_mean_px": difference_mean,
        "raft_lk_difference_median_px": difference_median,
    }
    (output_dir / "statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="RAFT-Small + ORB keypoint optical-flow baseline")
    parser.add_argument("--data", type=Path, default=Path("data/official_torchvision_sample"))
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=216)
    args = parser.parse_args()
    if args.width % 8 or args.height % 8:
        raise ValueError("RAFT input width and height must be divisible by 8")

    pairs = [
        ("pair1", args.data / "pair1_frame1.png", args.data / "pair1_frame2.png"),
        ("pair2", args.data / "pair2_frame1.png", args.data / "pair2_frame2.png"),
    ]
    estimator = RaftSmallEstimator()
    rows = []
    for name, frame1, frame2 in pairs:
        print(f"Processing {name}: {frame1.name} -> {frame2.name}")
        rows.append(process_pair(estimator, frame1, frame2, args.output / name, args.width, args.height))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Results saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
