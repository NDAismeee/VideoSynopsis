import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from io_utils import (
    count_unique_track_ids,
    ensure_parent,
    get_video_properties,
    iter_video_frames,
    load_tracks_by_frame,
    setup_logging,
)

logger = setup_logging("visualize_tracks")


def track_color(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id)
    b, g, r = (int(v) for v in rng.integers(80, 255, size=3))
    return int(b), int(g), int(r)


def _format_conf(conf: float) -> str:
    if conf < 0:
        return "N/A"
    return f"{conf:.2f}"


def _draw_label(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    ty = max(th + 6, y)
    cv2.rectangle(
        frame,
        (x, ty - th - 6),
        (x + tw + 6, ty + baseline),
        color,
        -1,
    )
    cv2.putText(
        frame,
        text,
        (x + 3, ty - 3),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def _draw_hud(
    frame: np.ndarray,
    frame_id: int,
    visible_count: int,
    total_unique_so_far: int,
    total_unique_final: int | None,
) -> None:
    lines = [
        f"Frame: {frame_id}",
        f"Visible: {visible_count}",
        f"Total persons (unique): {total_unique_so_far}",
    ]
    if total_unique_final is not None:
        lines.append(f"Final count: {total_unique_final}")

    y = 28
    for line in lines:
        cv2.putText(
            frame,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += 30


def run_track_visualization(
    video_path: Path,
    track_csv: Path,
    output_video: Path,
    summary_json: Path | None = None,
    valid_tube_ids: set[int] | None = None,
) -> dict[str, Any]:
    video_path = Path(video_path)
    track_csv = Path(track_csv)
    output_video = Path(output_video)
    ensure_parent(output_video)

    tracks_by_frame = load_tracks_by_frame(track_csv)
    all_track_ids = count_unique_track_ids(track_csv)
    seen_ids: set[int] = set()

    width, height, fps = get_video_properties(video_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create output video: {output_video}")

    total_unique = len(all_track_ids)
    logger.info(
        "Rendering tracked video: %s -> %s (%d unique persons)",
        video_path,
        output_video,
        total_unique,
    )

    try:
        for frame_id, frame in iter_video_frames(video_path):
            frame_tracks = tracks_by_frame.get(frame_id, [])
            for row in frame_tracks:
                seen_ids.add(int(row["track_id"]))

            for row in frame_tracks:
                tid = int(row["track_id"])
                x = int(float(row["x"]))
                y = int(float(row["y"]))
                w = int(float(row["w"]))
                h = int(float(row["h"]))
                conf = float(row.get("conf", -1))
                color = track_color(tid)

                x2 = min(x + w, width - 1)
                y2 = min(y + h, height - 1)
                cv2.rectangle(frame, (x, y), (x2, y2), color, 2)
                label = f"ID:{tid} conf:{_format_conf(conf)}"
                _draw_label(frame, label, x, y, color)

            _draw_hud(
                frame,
                frame_id=frame_id,
                visible_count=len(frame_tracks),
                total_unique_so_far=len(seen_ids),
                total_unique_final=total_unique,
            )
            writer.write(frame)

            if frame_id % 100 == 0:
                logger.info("Rendered frame %d", frame_id)
    finally:
        writer.release()

    valid_count = len(valid_tube_ids) if valid_tube_ids is not None else None
    summary: dict[str, Any] = {
        "video_path": str(video_path),
        "track_csv": str(track_csv),
        "output_video": str(output_video),
        "total_unique_persons": total_unique,
        "unique_track_ids": sorted(all_track_ids),
        "total_track_rows": sum(len(v) for v in tracks_by_frame.values()),
    }
    if valid_count is not None:
        summary["total_valid_persons"] = valid_count
        summary["valid_tube_ids"] = sorted(valid_tube_ids)

    if summary_json is not None:
        summary_json = Path(summary_json)
        ensure_parent(summary_json)
        with summary_json.open("w") as f:
            json.dump(summary, f, indent=2)

    logger.info(
        "Visualization saved: %s | total unique persons = %d",
        output_video,
        total_unique,
    )
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Render tracked person video")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()
    run_track_visualization(
        args.video,
        args.tracks,
        args.output,
        summary_json=args.summary,
    )
