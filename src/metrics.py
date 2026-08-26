import cv2
import numpy as np


def endpoint_error(predicted: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    """Per-pixel Euclidean endpoint error for HxWx2 flow arrays."""
    if predicted.shape != ground_truth.shape or predicted.shape[-1] != 2:
        raise ValueError("predicted and ground_truth must both have shape HxWx2")
    return np.linalg.norm(predicted - ground_truth, axis=2)


def kitti_outlier_mask(
    predicted: np.ndarray, ground_truth: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """KITTI Fl outlier: EPE > 3 px and relative error > 5%."""
    epe = endpoint_error(predicted, ground_truth)
    magnitude = np.linalg.norm(ground_truth, axis=2)
    relative = epe / np.maximum(magnitude, 1e-6)
    return valid & (epe > 3.0) & (relative > 0.05)


def summarize_region(
    predicted: np.ndarray, ground_truth: np.ndarray, region_mask: np.ndarray
) -> dict[str, float | int | None]:
    count = int(region_mask.sum())
    if count == 0:
        return {"count": 0, "epe_mean": None, "epe_median": None, "fl_all_percent": None}
    epe = endpoint_error(predicted, ground_truth)[region_mask]
    outliers = kitti_outlier_mask(predicted, ground_truth, region_mask)
    return {
        "count": count,
        "epe_mean": float(epe.mean()),
        "epe_median": float(np.median(epe)),
        "fl_all_percent": float(100.0 * outliers.sum() / count),
    }


def keypoint_mask(frame_bgr: np.ndarray, valid: np.ndarray, max_points: int = 1000) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=max_points)
    keypoints = orb.detect(gray, None)
    mask = np.zeros(gray.shape, dtype=bool)
    height, width = gray.shape
    for keypoint in keypoints:
        x, y = np.rint(keypoint.pt).astype(int)
        if 0 <= x < width and 0 <= y < height and valid[y, x]:
            mask[y, x] = True
    return mask


def edge_mask(frame_bgr: np.ndarray, valid: np.ndarray, dilation: int = 3) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    kernel = np.ones((dilation, dilation), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    return (edges > 0) & valid
