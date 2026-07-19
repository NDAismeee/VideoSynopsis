import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from foreground_extraction import (
    extract_foreground_patch,
    get_or_interpolate_bbox,
)
from io_utils import (
    ensure_parent,
    get_video_properties,
    iter_video_frames,
    setup_logging,
)

logger = setup_logging("render_synopsis")


def _flush_logs() -> None:
    for handler in logger.handlers:
        handler.flush()
    sys.stdout.flush()


def validate_render_config(
    foreground_diff_threshold: int,
    foreground_morph_kernel_size: int,
    foreground_feather_sigma: float,
    bbox_interpolation_max_gap: int,
    synopsis_codec: str,
) -> None:
    if foreground_diff_threshold < 0:
        raise ValueError("foreground_diff_threshold must be >= 0")
    if foreground_morph_kernel_size <= 0:
        raise ValueError("foreground_morph_kernel_size must be positive")
    if foreground_morph_kernel_size % 2 == 0:
        raise ValueError("foreground_morph_kernel_size must be odd")
    if foreground_feather_sigma < 0:
        raise ValueError("foreground_feather_sigma must be >= 0")
    if bbox_interpolation_max_gap < 0:
        raise ValueError("bbox_interpolation_max_gap must be >= 0")
    if len(synopsis_codec) != 4:
        raise ValueError("synopsis_codec must contain exactly 4 characters")


def load_tubes_by_id(path: Path) -> dict[int, dict[str, Any]]:
    path = Path(path)
    with path.open("r") as f:
        data = json.load(f)
    tubes = data.get("tubes", [])
    return {int(tube["tube_id"]): tube for tube in tubes}


def load_schedule(path: Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r") as f:
        return json.load(f)


def build_frame_lookups(
    tubes_by_id: dict[int, dict[str, Any]],
) -> dict[int, dict[int, dict[str, Any]]]:
    return {
        tube_id: {
            int(frame["frame_id"]): frame
            for frame in tube["frames"]
        }
        for tube_id, tube in tubes_by_id.items()
    }


def build_tasks_by_original_frame(
    schedule_items: list[dict[str, Any]],
    tubes_by_id: dict[int, dict[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    tasks_by_original_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for item in schedule_items:
        tube_id = int(item["tube_id"])
        if tube_id not in tubes_by_id:
            raise ValueError(f"Schedule references unknown tube_id={tube_id}")

        tube = tubes_by_id[tube_id]
        original_start = int(
            item.get("original_start_frame", tube["start_frame"])
        )
        synopsis_start = int(item["synopsis_start_frame"])
        synopsis_end = int(item["synopsis_end_frame"])
        duration = synopsis_end - synopsis_start + 1
        importance_rank = int(item.get("importance_rank", -1))

        if synopsis_start < 0:
            raise ValueError(f"Invalid synopsis_start_frame for tube {tube_id}")
        if synopsis_end < synopsis_start:
            raise ValueError(f"Invalid synopsis_end_frame for tube {tube_id}")

        for offset in range(duration):
            synopsis_frame = synopsis_start + offset
            original_frame = original_start + offset
            tasks_by_original_frame[original_frame].append(
                {
                    "tube_id": tube_id,
                    "synopsis_frame": synopsis_frame,
                    "original_frame": original_frame,
                    "importance_rank": importance_rank,
                }
            )

    return dict(tasks_by_original_frame)


def sort_patches_for_compositing(
    patches: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return sorted(
        patches,
        key=lambda patch: (
            patch["bbox_xyxy"][3],
            -patch["importance_rank"],
        ),
    )


def alpha_blend_patch(
    canvas: np.ndarray,
    crop: np.ndarray,
    alpha: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
) -> None:
    x1, y1, x2, y2 = bbox_xyxy
    roi = canvas[y1:y2, x1:x2]

    if crop.shape[:2] != alpha.shape:
        raise ValueError("crop and alpha must have matching spatial dimensions")
    if roi.shape[:2] != crop.shape[:2]:
        raise ValueError("crop and canvas ROI must have matching spatial dimensions")

    alpha_3 = alpha[..., None]
    blended = (
        alpha_3 * crop.astype(np.float32)
        + (1.0 - alpha_3) * roi.astype(np.float32)
    )
    canvas[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)


def render_synopsis_video(
    video_path: Path,
    tube_json_path: Path,
    schedule_json_path: Path,
    background_path: Path,
    output_video_path: Path,
    summary_json_path: Path | None = None,
    foreground_bbox_padding: int = 4,
    diff_threshold: int = 25,
    morph_kernel_size: int = 5,
    feather_sigma: float = 2.0,
    bbox_interpolation_max_gap: int = 10,
    codec: str = "mp4v",
) -> dict[str, Any]:
    validate_render_config(
        diff_threshold,
        morph_kernel_size,
        feather_sigma,
        bbox_interpolation_max_gap,
        codec,
    )

    video_path = Path(video_path)
    tube_json_path = Path(tube_json_path)
    schedule_json_path = Path(schedule_json_path)
    background_path = Path(background_path)
    output_video_path = Path(output_video_path)

    tubes_by_id = load_tubes_by_id(tube_json_path)
    schedule = load_schedule(schedule_json_path)
    schedule_items = schedule.get("schedule", [])
    synopsis_num_frames = int(schedule.get("synopsis_num_frames", 0))

    if synopsis_num_frames <= 0:
        raise ValueError("schedule synopsis_num_frames must be positive")
    if not schedule_items:
        raise ValueError("schedule contains no items")

    lookups_by_id = build_frame_lookups(tubes_by_id)
    tasks_by_original_frame = build_tasks_by_original_frame(
        schedule_items,
        tubes_by_id,
    )

    width, height, fps = get_video_properties(video_path)
    background = cv2.imread(str(background_path))
    if background is None:
        raise FileNotFoundError(f"Failed to read background: {background_path}")
    if background.shape[1] != width or background.shape[0] != height:
        raise ValueError(
            f"Background size {background.shape[1]}x{background.shape[0]} "
            f"does not match video size {width}x{height}"
        )

    num_interpolated_bboxes = 0
    num_skipped_missing_bbox = 0
    num_skipped_empty_mask = 0
    num_foreground_patches = 0

    patches_by_synopsis_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    needed_original_frames = set(tasks_by_original_frame.keys())

    logger.info(
        "Extracting foreground patches: %d original frames | %d synopsis frames",
        len(needed_original_frames),
        synopsis_num_frames,
    )
    _flush_logs()

    extract_t0 = time.perf_counter()
    processed_original = 0

    for frame_id, frame in iter_video_frames(video_path):
        tasks = tasks_by_original_frame.get(frame_id)
        if not tasks:
            continue

        processed_original += 1
        for task in tasks:
            tube_id = int(task["tube_id"])
            original_frame = int(task["original_frame"])
            synopsis_frame = int(task["synopsis_frame"])
            lookup = lookups_by_id[tube_id]

            bbox = get_or_interpolate_bbox(
                lookup,
                original_frame,
                max_gap=bbox_interpolation_max_gap,
            )
            if bbox is None:
                num_skipped_missing_bbox += 1
                continue
            if original_frame not in lookup:
                num_interpolated_bboxes += 1

            patch = extract_foreground_patch(
                frame=frame,
                background=background,
                bbox=bbox,
                bbox_padding=foreground_bbox_padding,
                diff_threshold=diff_threshold,
                morph_kernel_size=morph_kernel_size,
                feather_sigma=feather_sigma,
            )
            if patch is None:
                num_skipped_empty_mask += 1
                continue

            patches_by_synopsis_frame[synopsis_frame].append(
                {
                    "tube_id": tube_id,
                    "bbox_xyxy": patch["bbox_xyxy"],
                    "crop": patch["crop"],
                    "alpha": patch["alpha"],
                    "importance_rank": int(task["importance_rank"]),
                }
            )
            num_foreground_patches += 1

        if processed_original % 100 == 0 or processed_original == len(
            needed_original_frames
        ):
            logger.info(
                "Extracted patches from %d/%d original frames | "
                "patches=%d | %.1fs",
                processed_original,
                len(needed_original_frames),
                num_foreground_patches,
                time.perf_counter() - extract_t0,
            )
            _flush_logs()

    logger.info(
        "Foreground extraction done: %d patches | interpolated=%d | "
        "skipped_bbox=%d | skipped_mask=%d",
        num_foreground_patches,
        num_interpolated_bboxes,
        num_skipped_missing_bbox,
        num_skipped_empty_mask,
    )
    _flush_logs()

    ensure_parent(output_video_path)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(
        str(output_video_path),
        fourcc,
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {output_video_path}")

    render_t0 = time.perf_counter()
    try:
        logger.info("Rendering synopsis video: %d frames", synopsis_num_frames)
        _flush_logs()

        for synopsis_frame in range(synopsis_num_frames):
            canvas = background.copy()
            patches = sort_patches_for_compositing(
                patches_by_synopsis_frame.get(synopsis_frame, [])
            )
            for patch in patches:
                alpha_blend_patch(
                    canvas=canvas,
                    crop=patch["crop"],
                    alpha=patch["alpha"],
                    bbox_xyxy=patch["bbox_xyxy"],
                )
            writer.write(canvas)

            if synopsis_frame == 0 or (synopsis_frame + 1) % 200 == 0:
                logger.info(
                    "Rendered %d/%d synopsis frames | %.1fs",
                    synopsis_frame + 1,
                    synopsis_num_frames,
                    time.perf_counter() - render_t0,
                )
                _flush_logs()
    finally:
        writer.release()

    summary = {
        "video_path": str(video_path),
        "background_path": str(background_path),
        "tube_json_path": str(tube_json_path),
        "schedule_json_path": str(schedule_json_path),
        "output_video_path": str(output_video_path),
        "width": width,
        "height": height,
        "fps": fps,
        "synopsis_num_frames": synopsis_num_frames,
        "num_schedule_items": len(schedule_items),
        "num_foreground_patches": num_foreground_patches,
        "num_interpolated_bboxes": num_interpolated_bboxes,
        "num_skipped_missing_bbox": num_skipped_missing_bbox,
        "num_skipped_empty_mask": num_skipped_empty_mask,
        "foreground_method": "background_difference",
        "parameters": {
            "foreground_bbox_padding": foreground_bbox_padding,
            "diff_threshold": diff_threshold,
            "morph_kernel_size": morph_kernel_size,
            "feather_sigma": feather_sigma,
            "bbox_interpolation_max_gap": bbox_interpolation_max_gap,
            "codec": codec,
        },
        "elapsed_seconds": {
            "extraction": round(time.perf_counter() - extract_t0, 2),
            "rendering": round(time.perf_counter() - render_t0, 2),
        },
    }

    if summary_json_path is not None:
        summary_json_path = Path(summary_json_path)
        ensure_parent(summary_json_path)
        with summary_json_path.open("w") as f:
            json.dump(summary, f, indent=2)

    logger.info(
        "Synopsis video saved: %s | %d frames | %.1fs total render",
        output_video_path,
        synopsis_num_frames,
        time.perf_counter() - render_t0,
    )
    _flush_logs()

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Render video synopsis")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--tubes-json", type=Path, required=True)
    parser.add_argument("--schedule-json", type=Path, required=True)
    parser.add_argument("--background", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--foreground-bbox-padding", type=int, default=4)
    parser.add_argument("--diff-threshold", type=int, default=25)
    parser.add_argument("--morph-kernel-size", type=int, default=5)
    parser.add_argument("--feather-sigma", type=float, default=2.0)
    parser.add_argument("--bbox-interpolation-max-gap", type=int, default=10)
    parser.add_argument("--codec", type=str, default="mp4v")
    args = parser.parse_args()

    render_synopsis_video(
        video_path=args.video,
        tube_json_path=args.tubes_json,
        schedule_json_path=args.schedule_json,
        background_path=args.background,
        output_video_path=args.output,
        summary_json_path=args.summary,
        foreground_bbox_padding=args.foreground_bbox_padding,
        diff_threshold=args.diff_threshold,
        morph_kernel_size=args.morph_kernel_size,
        feather_sigma=args.feather_sigma,
        bbox_interpolation_max_gap=args.bbox_interpolation_max_gap,
        codec=args.codec,
    )
