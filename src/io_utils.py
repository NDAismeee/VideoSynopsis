import csv
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Generator

import cv2
import numpy as np

DETECTION_COLUMNS = [
    "frame_id",
    "det_id",
    "x",
    "y",
    "w",
    "h",
    "conf",
    "class_id",
    "class_name",
]

TRACK_COLUMNS = [
    "frame_id",
    "track_id",
    "x",
    "y",
    "w",
    "h",
    "conf",
    "class_id",
    "class_name",
]

SYNOCLIP_PERSON_CLASS_ID = 1


def setup_logging(name: str, log_dir: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / f"{name}.log")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def xyxy_to_xywh(x1: float, y1: float, x2: float, y2: float) -> tuple[int, int, int, int]:
    x = int(round(x1))
    y = int(round(y1))
    w = int(round(max(0.0, x2 - x1)))
    h = int(round(max(0.0, y2 - y1)))
    return x, y, w, h


def ltrb_to_xywh(left: float, top: float, right: float, bottom: float) -> tuple[int, int, int, int]:
    return xyxy_to_xywh(left, top, right, bottom)


def iter_video_frames(
    video_path: Path,
) -> Generator[tuple[int, np.ndarray], None, None]:
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        frame_id = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_id += 1
            yield frame_id, frame
    finally:
        cap.release()


def get_video_frame_count(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return count if count > 0 else 0
    finally:
        cap.release()


def save_detection_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    ensure_parent(output_path)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DETECTION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def save_track_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    ensure_parent(output_path)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRACK_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def load_tracks_by_frame(track_csv: Path) -> dict[int, list[dict[str, Any]]]:
    track_csv = Path(track_csv)
    if not track_csv.is_file():
        raise FileNotFoundError(f"Track CSV not found: {track_csv}")

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with track_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            grouped[int(row["frame_id"])].append(row)
    return dict(grouped)


def count_unique_track_ids(track_csv: Path) -> set[int]:
    track_csv = Path(track_csv)
    ids: set[int] = set()
    with track_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ids.add(int(row["track_id"]))
    return ids


def get_video_properties(video_path: Path) -> tuple[int, int, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0 or fps > 1000:
            fps = 25.0
        return width, height, fps
    finally:
        cap.release()


def load_detections_by_frame(detection_csv: Path) -> dict[int, list[tuple[list[int], float, str]]]:
    detection_csv = Path(detection_csv)
    if not detection_csv.is_file():
        raise FileNotFoundError(f"Detection CSV not found: {detection_csv}")

    grouped: dict[int, list[tuple[list[int], float, str]]] = defaultdict(list)
    with detection_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_id = int(row["frame_id"])
            bbox = [
                int(float(row["x"])),
                int(float(row["y"])),
                int(float(row["w"])),
                int(float(row["h"])),
            ]
            conf = float(row["conf"])
            class_name = row.get("class_name", "person")
            grouped[frame_id].append((bbox, conf, class_name))
    return dict(grouped)


def save_pipeline_log(log_path: Path, payload: dict[str, Any]) -> None:
    ensure_parent(log_path)
    with log_path.open("w") as f:
        json.dump(payload, f, indent=2)
