import cv2
import numpy as np


def draw_keypoints(frame: np.ndarray, keypoints: list[cv2.KeyPoint]) -> np.ndarray:
    return cv2.drawKeypoints(
        frame,
        keypoints,
        None,
        color=(0, 255, 255),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )


def draw_flow_arrows(
    frame: np.ndarray,
    starts: np.ndarray,
    vectors: np.ndarray,
    color: tuple[int, int, int],
    limit: int = 180,
    scale: float = 8.0,
) -> np.ndarray:
    canvas = frame.copy()
    magnitudes = np.linalg.norm(vectors, axis=1)
    selected = np.argsort(magnitudes)[-min(limit, len(starts)) :]
    for index in selected:
        start = tuple(np.rint(starts[index]).astype(int))
        end = tuple(np.rint(starts[index] + scale * vectors[index]).astype(int))
        cv2.circle(canvas, start, 2, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.arrowedLine(canvas, start, end, color, 1, cv2.LINE_AA, tipLength=0.25)
    cv2.putText(canvas, f"Arrow length x{scale:g}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return canvas


def draw_comparison(
    frame: np.ndarray,
    starts: np.ndarray,
    raft_vectors: np.ndarray,
    lk_points: np.ndarray,
    valid: np.ndarray,
    limit: int = 120,
    scale: float = 8.0,
) -> np.ndarray:
    canvas = frame.copy()
    indices = np.flatnonzero(valid)[:limit]
    for index in indices:
        start = tuple(np.rint(starts[index]).astype(int))
        raft_end = tuple(np.rint(starts[index] + scale * raft_vectors[index]).astype(int))
        lk_end = tuple(np.rint(starts[index] + scale * (lk_points[index] - starts[index])).astype(int))
        cv2.arrowedLine(canvas, start, raft_end, (0, 0, 255), 1, cv2.LINE_AA, tipLength=0.25)
        cv2.arrowedLine(canvas, start, lk_end, (0, 255, 0), 1, cv2.LINE_AA, tipLength=0.25)
    cv2.putText(canvas, f"RAFT red | LK green | arrows x{scale:g}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return canvas


def make_summary(images: list[np.ndarray], labels: list[str]) -> np.ndarray:
    panels = []
    for image, label in zip(images, labels):
        panel = image.copy()
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 32), (0, 0, 0), -1)
        cv2.putText(panel, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(panel)
    return np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:4])])
