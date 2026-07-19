from pathlib import Path
from typing import Any

from ultralytics import YOLO

from io_utils import (
    ensure_parent,
    iter_video_frames,
    save_detection_csv,
    setup_logging,
    xyxy_to_xywh,
)

YOLO12M_MODEL = "yolo12m.pt"
PERSON_CLASS_NAME = "person"
PERSON_CLASS_ID_YOLO = 0

logger = setup_logging("detect_person_yolov12")


def load_yolov12m(model_path: str = YOLO12M_MODEL) -> YOLO:
    logger.info("Loading YOLOv12m model: %s", model_path)
    try:
        model = YOLO(model_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load YOLO model {model_path}") from exc
    return model


def _extract_person_detections(
    result,
    frame_id: int,
    conf_threshold: float,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return records

    names = result.names
    det_id = 0
    for box in boxes:
        cls_id = int(box.cls[0].item())
        class_name = names.get(cls_id, str(cls_id))
        if class_name != PERSON_CLASS_NAME and cls_id != PERSON_CLASS_ID_YOLO:
            continue

        conf = float(box.conf[0].item())
        if conf < conf_threshold:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        x, y, w, h = xyxy_to_xywh(x1, y1, x2, y2)
        records.append(
            {
                "frame_id": frame_id,
                "det_id": det_id,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "conf": round(conf, 4),
                "class_id": PERSON_CLASS_ID_YOLO,
                "class_name": PERSON_CLASS_NAME,
            }
        )
        det_id += 1
    return records


def run_person_detection(
    video_path: Path,
    output_csv: Path,
    conf_threshold: float = 0.25,
    model_path: str = YOLO12M_MODEL,
) -> list[dict[str, Any]]:
    video_path = Path(video_path)
    output_csv = Path(output_csv)
    ensure_parent(output_csv)

    model = load_yolov12m(model_path)
    all_records: list[dict[str, Any]] = []
    frame_count = 0

    logger.info("Running person detection on %s", video_path)
    for frame_id, frame in iter_video_frames(video_path):
        results = model(frame, verbose=False)
        if not results:
            continue
        frame_records = _extract_person_detections(
            results[0], frame_id, conf_threshold
        )
        all_records.extend(frame_records)
        frame_count = frame_id
        if frame_id % 100 == 0:
            logger.info("Processed frame %d (%d person dets so far)", frame_id, len(all_records))

    if frame_count == 0:
        raise RuntimeError(f"No frames read from video: {video_path}")

    save_detection_csv(all_records, output_csv)
    logger.info(
        "Saved %d person detections across %d frames to %s",
        len(all_records),
        frame_count,
        output_csv,
    )
    return all_records


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLOv12m person detection")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--model", type=str, default=YOLO12M_MODEL)
    args = parser.parse_args()
    run_person_detection(args.video, args.output, args.conf, args.model)
