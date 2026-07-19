from typing import Any

import cv2
import numpy as np


def clip_bbox_xywh(
    bbox: list[int] | tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    padding: int = 0,
) -> tuple[int, int, int, int] | None:
    x, y, w, h = bbox
    x1 = max(0, int(x) - padding)
    y1 = max(0, int(y) - padding)
    x2 = min(frame_width, int(x) + int(w) + padding)
    y2 = min(frame_height, int(y) + int(h) + padding)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def get_or_interpolate_bbox(
    frame_lookup: dict[int, dict[str, Any]],
    frame_id: int,
    max_gap: int = 10,
) -> list[int] | None:
    if frame_id in frame_lookup:
        return list(frame_lookup[frame_id]["bbox"])

    observed = sorted(frame_lookup.keys())
    prev_id = None
    next_id = None
    for fid in observed:
        if fid < frame_id:
            prev_id = fid
        elif fid > frame_id:
            next_id = fid
            break

    if prev_id is None or next_id is None:
        return None
    if (next_id - prev_id) > max_gap:
        return None

    prev_bbox = frame_lookup[prev_id]["bbox"]
    next_bbox = frame_lookup[next_id]["bbox"]
    alpha = (frame_id - prev_id) / (next_id - prev_id)
    return [
        int(round((1.0 - alpha) * prev_bbox[i] + alpha * next_bbox[i]))
        for i in range(4)
    ]


def extract_foreground_patch(
    frame: np.ndarray,
    background: np.ndarray,
    bbox: list[int],
    bbox_padding: int = 4,
    diff_threshold: int = 25,
    morph_kernel_size: int = 5,
    feather_sigma: float = 2.0,
    min_foreground_ratio: float = 0.01,
) -> dict[str, Any] | None:
    height, width = frame.shape[:2]
    clipped = clip_bbox_xywh(bbox, width, height, bbox_padding)
    if clipped is None:
        return None

    x1, y1, x2, y2 = clipped
    frame_crop = frame[y1:y2, x1:x2]
    background_crop = background[y1:y2, x1:x2]

    diff = cv2.absdiff(frame_crop, background_crop)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(
        gray_diff,
        diff_threshold,
        255,
        cv2.THRESH_BINARY,
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (morph_kernel_size, morph_kernel_size),
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    foreground_ratio = np.count_nonzero(mask) / mask.size
    if foreground_ratio < min_foreground_ratio:
        return None

    alpha = mask.astype(np.float32) / 255.0
    alpha = cv2.GaussianBlur(
        alpha,
        ksize=(0, 0),
        sigmaX=feather_sigma,
    )
    alpha = np.clip(alpha, 0.0, 1.0)

    return {
        "crop": frame_crop.copy(),
        "alpha": alpha,
        "bbox_xyxy": (x1, y1, x2, y2),
    }
