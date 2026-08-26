import numpy as np

from src.metrics import endpoint_error, kitti_outlier_mask, summarize_region


def main() -> None:
    ground_truth = np.zeros((4, 5, 2), dtype=np.float32)
    predicted = ground_truth.copy()
    predicted[1, 2] = (3.0, 4.0)
    valid = np.ones((4, 5), dtype=bool)
    epe = endpoint_error(predicted, ground_truth)
    assert epe[1, 2] == 5.0
    assert np.count_nonzero(epe) == 1
    outliers = kitti_outlier_mask(predicted, ground_truth, valid)
    assert outliers[1, 2]
    stats = summarize_region(predicted, ground_truth, valid)
    assert stats["count"] == 20
    assert abs(float(stats["epe_mean"]) - 0.25) < 1e-6
    assert abs(float(stats["fl_all_percent"]) - 5.0) < 1e-6
    print("Metric tests: OK")


if __name__ == "__main__":
    main()
