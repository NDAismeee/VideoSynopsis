from pathlib import Path
from typing import Any

from deep_sort_realtime.deepsort_tracker import DeepSort

from io_utils import (
    SYNOCLIP_PERSON_CLASS_ID,
    ensure_parent,
    iter_video_frames,
    load_detections_by_frame,
    ltrb_to_xywh,
    save_track_csv,
    setup_logging,
)

logger = setup_logging("track_person_deepsort")


def load_deepsort(
    max_age: int = 30,
    n_init: int = 3,
    max_iou_distance: float = 0.7,
) -> DeepSort:
    return DeepSort(
        max_age=max_age,
        n_init=n_init,
        max_iou_distance=max_iou_distance,
        embedder="mobilenet",
        half=False,
        bgr=True,
    )


def _track_confidence(track) -> float:
    if hasattr(track, "det_conf") and track.det_conf is not None:
        return float(track.det_conf)
    if hasattr(track, "confidence") and track.confidence is not None:
        return float(track.confidence)
    return -1.0


def run_person_tracking(
    video_path: Path,
    detection_csv: Path,
    output_csv: Path,
    max_age: int = 30,
    n_init: int = 3,
) -> list[dict[str, Any]]:
    video_path = Path(video_path)
    detection_csv = Path(detection_csv)
    output_csv = Path(output_csv)
    ensure_parent(output_csv)

    detections_by_frame = load_detections_by_frame(detection_csv)
    if not detections_by_frame:
        logger.warning("No detections found in %s", detection_csv)

    tracker = load_deepsort(max_age=max_age, n_init=n_init)
    track_records: list[dict[str, Any]] = []

    logger.info("Running DeepSORT on %s", video_path)
    for frame_id, frame in iter_video_frames(video_path):
        frame_dets = detections_by_frame.get(frame_id, [])
        tracks = tracker.update_tracks(frame_dets, frame=frame)

        for track in tracks:
            if not track.is_confirmed():
                continue
            if track.time_since_update > 0:
                continue

            left, top, right, bottom = track.to_ltrb()
            x, y, w, h = ltrb_to_xywh(left, top, right, bottom)
            track_records.append(
                {
                    "frame_id": frame_id,
                    "track_id": int(track.track_id),
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "conf": round(_track_confidence(track), 4),
                    "class_id": SYNOCLIP_PERSON_CLASS_ID,
                    "class_name": "person",
                }
            )

        if frame_id % 100 == 0:
            logger.info("Tracked frame %d (%d track rows so far)", frame_id, len(track_records))

    save_track_csv(track_records, output_csv)
    logger.info("Saved %d track rows to %s", len(track_records), output_csv)
    return track_records


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DeepSORT person tracking")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_person_tracking(args.video, args.detections, args.output)
