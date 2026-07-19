import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from io_utils import (
    ensure_parent,
    get_video_frame_count,
    get_video_properties,
    iter_video_frames,
    load_tracks_by_frame,
    setup_logging,
)

logger = setup_logging("background_extraction")


def _flush_logs() -> None:
    for handler in logger.handlers:
        handler.flush()
    sys.stdout.flush()


def select_sample_frame_ids(
    total_frames: int,
    sample_count: int,
) -> list[int]:
    if total_frames <= 0:
        return []
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")

    sample_count = min(sample_count, total_frames)
    if sample_count == 1:
        return [1]

    frame_ids: list[int] = []
    for i in range(sample_count):
        frame_id = round(1 + i * (total_frames - 1) / (sample_count - 1))
        frame_id = max(1, min(total_frames, frame_id))
        frame_ids.append(frame_id)

    return sorted(set(frame_ids))


def expand_and_clip_bbox(
    bbox: list[int] | tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    padding: int,
) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    x1 = max(0, int(x) - padding)
    y1 = max(0, int(y) - padding)
    x2 = min(frame_width, int(x) + int(w) + padding)
    y2 = min(frame_height, int(y) + int(h) + padding)
    return x1, y1, x2, y2


def _track_bbox(row: dict[str, Any]) -> list[int]:
    return [
        int(float(row["x"])),
        int(float(row["y"])),
        int(float(row["w"])),
        int(float(row["h"])),
    ]


def build_person_exclusion_mask(
    frame_shape: tuple[int, int, int],
    tracks_in_frame: list[dict[str, Any]],
    bbox_padding: int,
) -> np.ndarray:
    height, width = frame_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)

    for row in tracks_in_frame:
        x1, y1, x2, y2 = expand_and_clip_bbox(
            _track_bbox(row),
            width,
            height,
            bbox_padding,
        )
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255

    return mask


def extract_clean_background(
    video_path: Path,
    track_csv: Path,
    output_path: Path,
    sample_count: int = 120,
    bbox_padding: int = 15,
    inpaint_radius: int = 3,
) -> dict[str, Any]:
    video_path = Path(video_path)
    track_csv = Path(track_csv)
    output_path = Path(output_path)

    if sample_count <= 0:
        raise ValueError("sample_count must be positive")

    width, height, _fps = get_video_properties(video_path)
    total_frames = get_video_frame_count(video_path)
    if total_frames <= 0:
        raise RuntimeError(f"Could not determine frame count for {video_path}")

    sample_frame_ids = set(
        select_sample_frame_ids(total_frames, sample_count)
    )
    tracks_by_frame = load_tracks_by_frame(track_csv)

    logger.info(
        "Background extraction: %d sampled frames from %d total | %dx%d",
        len(sample_frame_ids),
        total_frames,
        width,
        height,
    )
    _flush_logs()

    masked_frames: list[np.ndarray] = []
    original_frames: list[np.ndarray] = []
    collected = 0
    t0 = time.perf_counter()

    for frame_id, frame in iter_video_frames(video_path):
        if frame_id not in sample_frame_ids:
            continue

        if frame.shape[1] != width or frame.shape[0] != height:
            raise ValueError(
                f"Frame {frame_id} size {frame.shape[1]}x{frame.shape[0]} "
                f"does not match video properties {width}x{height}"
            )

        original_frames.append(frame.astype(np.float32))
        frame_float = frame.astype(np.float32)
        person_mask = build_person_exclusion_mask(
            frame.shape,
            tracks_by_frame.get(frame_id, []),
            bbox_padding,
        )
        frame_float[person_mask > 0] = np.nan
        masked_frames.append(frame_float)
        collected += 1

        if collected % 10 == 0 or collected == len(sample_frame_ids):
            logger.info(
                "Collected sample %d/%d | frame_id=%d | %.1fs",
                collected,
                len(sample_frame_ids),
                frame_id,
                time.perf_counter() - t0,
            )
            _flush_logs()

    if not masked_frames:
        raise RuntimeError("No sampled frames collected for background extraction")

    logger.info("Computing temporal median background...")
    _flush_logs()

    stack = np.stack(masked_frames, axis=0)
    background = np.nanmedian(stack, axis=0)

    missing_mask = (np.any(np.isnan(background), axis=2).astype(np.uint8)) * 255
    remaining_missing = int(np.count_nonzero(missing_mask))

    if remaining_missing > 0:
        logger.info(
            "Filling %d missing pixels with fallback median + inpainting",
            remaining_missing,
        )
        _flush_logs()

        fallback_background = np.median(
            np.stack(original_frames, axis=0),
            axis=0,
        )
        missing = np.any(np.isnan(background), axis=2)
        background[missing] = fallback_background[missing]

        background_uint8 = np.clip(background, 0, 255).astype(np.uint8)
        background_uint8 = cv2.inpaint(
            background_uint8,
            missing_mask,
            inpaint_radius,
            cv2.INPAINT_TELEA,
        )
        remaining_missing = int(
            np.count_nonzero(
                (np.any(np.isnan(background_uint8.astype(np.float32)), axis=2))
            )
        )
    else:
        background_uint8 = np.clip(background, 0, 255).astype(np.uint8)

    ensure_parent(output_path)
    ok = cv2.imwrite(str(output_path), background_uint8)
    if not ok:
        raise RuntimeError(f"Failed to write background image: {output_path}")

    elapsed = time.perf_counter() - t0
    logger.info(
        "Background saved: %s | sampled=%d | missing_pixels=%d | %.1fs",
        output_path,
        collected,
        remaining_missing,
        elapsed,
    )
    _flush_logs()

    return {
        "output_path": str(output_path),
        "sampled_frames": collected,
        "width": width,
        "height": height,
        "remaining_missing_pixels": remaining_missing,
        "elapsed_seconds": round(elapsed, 2),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract clean background image")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=120)
    parser.add_argument("--bbox-padding", type=int, default=15)
    parser.add_argument("--inpaint-radius", type=int, default=3)
    args = parser.parse_args()

    extract_clean_background(
        video_path=args.video,
        track_csv=args.tracks,
        output_path=args.output,
        sample_count=args.sample_count,
        bbox_padding=args.bbox_padding,
        inpaint_radius=args.inpaint_radius,
    )
