import cv2
import numpy as np


def detect_orb(frame_bgr: np.ndarray, max_points: int = 500) -> tuple[list[cv2.KeyPoint], np.ndarray]:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=max_points)
    keypoints = orb.detect(gray, None)
    keypoints = sorted(keypoints, key=lambda kp: kp.response, reverse=True)[:max_points]
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    return keypoints, points


def track_lk(
    frame1_bgr: np.ndarray, frame2_bgr: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float32), np.empty(0, dtype=bool)
    gray1 = cv2.cvtColor(frame1_bgr, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2_bgr, cv2.COLOR_BGR2GRAY)
    next_points, status, _ = cv2.calcOpticalFlowPyrLK(
        gray1,
        gray2,
        points.reshape(-1, 1, 2),
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    return next_points.reshape(-1, 2), status.reshape(-1).astype(bool)


def sample_flow(flow: np.ndarray, points: np.ndarray) -> np.ndarray:
    height, width = flow.shape[:2]
    xy = np.rint(points).astype(int)
    xy[:, 0] = np.clip(xy[:, 0], 0, width - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, height - 1)
    return flow[xy[:, 1], xy[:, 0]]
