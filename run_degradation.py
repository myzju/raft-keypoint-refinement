import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from run_demo import process_pair
from src.flow_model import RaftSmallEstimator
from src.io_utils import read_image, write_image


def build_degradations(source: Path, output: Path) -> dict[str, Path]:
    image = read_image(source)
    rng = np.random.default_rng(42)
    variants = {
        "original": image,
        "dark": np.clip(image.astype(np.float32) * 0.35, 0, 255).astype(np.uint8),
        "blur": cv2.GaussianBlur(image, (15, 15), 3),
        "noise": np.clip(image.astype(np.float32) + rng.normal(0, 22, image.shape), 0, 255).astype(np.uint8),
    }
    paths = {}
    for name, variant in variants.items():
        path = output / f"frame2_{name}.png"
        write_image(path, variant)
        paths[name] = path
    return paths


def main() -> None:
    data = Path("data/official_torchvision_sample")
    derived = Path("data/derived_degradations")
    output = Path("outputs/degradation")
    frame1 = data / "pair1_frame1.png"
    variants = build_degradations(data / "pair1_frame2.png", derived)
    estimator = RaftSmallEstimator()
    rows = []
    for name, frame2 in variants.items():
        print(f"Processing degradation: {name}")
        row = process_pair(estimator, frame1, frame2, output / name, 384, 216)
        row["condition"] = name
        rows.append(row)
    with (output / "degradation_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = ["condition"] + [key for key in rows[0] if key != "condition"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    conditions = [str(row["condition"]) for row in rows]
    valid_rates = [float(row["lk_valid_rate"]) for row in rows]
    key_flow = [float(row["keypoint_flow_mean_px"]) for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].bar(conditions, valid_rates, color="#4C78A8")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("LK valid tracking rate")
    axes[0].set_ylabel("rate")
    axes[1].bar(conditions, key_flow, color="#F58518")
    axes[1].set_title("RAFT mean flow at ORB points")
    axes[1].set_ylabel("pixels")
    figure.suptitle("Image degradation experiment")
    figure.tight_layout()
    figure.savefig(output / "degradation_chart.png", dpi=180)
    plt.close(figure)
    print(f"Results saved to: {output.resolve()}")


if __name__ == "__main__":
    main()
