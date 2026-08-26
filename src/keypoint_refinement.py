import cv2
import numpy as np

from src.keypoints import detect_orb, sample_flow


def refine_flow_with_keypoints(
    frame1_bgr: np.ndarray,
    frame2_bgr: np.ndarray,
    raft_flow: np.ndarray,
    max_points: int = 1000,
    fb_threshold: float = 1.5,
    radius: int = 7,
    strength: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Locally blend reliable LK keypoint flow into a dense RAFT prediction.

    Reliability is decided without ground truth using forward-backward LK error.
    Returns refined flow, reliable point coordinates, and their LK flow vectors.
    """
    _, points = detect_orb(frame1_bgr, max_points=max_points)
    if len(points) == 0:
        return raft_flow.copy(), points, np.empty((0, 2), dtype=np.float32)

    gray1 = cv2.cvtColor(frame1_bgr, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2_bgr, cv2.COLOR_BGR2GRAY)
    lk_args = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    forward, status_f, _ = cv2.calcOpticalFlowPyrLK(
        gray1, gray2, points.reshape(-1, 1, 2), None, **lk_args
    )
    backward, status_b, _ = cv2.calcOpticalFlowPyrLK(gray2, gray1, forward, None, **lk_args)
    forward = forward.reshape(-1, 2)
    backward = backward.reshape(-1, 2)
    height, width = gray1.shape
    inside = (
        (forward[:, 0] >= 0)
        & (forward[:, 0] < width)
        & (forward[:, 1] >= 0)
        & (forward[:, 1] < height)
    )
    fb_error = np.linalg.norm(backward - points, axis=1)
    reliable = status_f.reshape(-1).astype(bool) & status_b.reshape(-1).astype(bool)
    reliable &= inside & np.isfinite(fb_error) & (fb_error <= fb_threshold)
    points = points[reliable]
    lk_flow = forward[reliable] - points
    if len(points) == 0:
        return raft_flow.copy(), points, np.empty((0, 2), dtype=np.float32)

    correction = lk_flow - sample_flow(raft_flow, points)
    correction_sum = np.zeros_like(raft_flow, dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    sigma = max(radius / 2.0, 1.0)
    for (x, y), delta in zip(points, correction):
        cx, cy = np.rint([x, y]).astype(int)
        x0, x1 = max(0, cx - radius), min(width, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(height, cy + radius + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        weights = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2)).astype(np.float32)
        correction_sum[y0:y1, x0:x1] += weights[..., None] * delta
        weight_sum[y0:y1, x0:x1] += weights

    refined = raft_flow.copy()
    covered = weight_sum > 1e-6
    refined[covered] += strength * correction_sum[covered] / weight_sum[covered, None]
    return refined, points, lk_flow
