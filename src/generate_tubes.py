import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def bbox_area(row: dict[str, str]) -> int:
    return int(row["w"]) * int(row["h"])


def bbox_center(row: dict[str, str]) -> tuple[float, float]:
    x = int(row["x"])
    y = int(row["y"])
    w = int(row["w"])
    h = int(row["h"])
    return (x + w / 2.0, y + h / 2.0)


def movement_distance(rows: list[dict[str, str]]) -> float:
    rows = sorted(rows, key=lambda r: int(r["frame_id"]))
    c1 = bbox_center(rows[0])
    c2 = bbox_center(rows[-1])
    return math.sqrt((c2[0] - c1[0]) ** 2 + (c2[1] - c1[1]) ** 2)


def generate_tubes_from_tracks(
    track_csv: Path | str,
    min_tube_duration: int = 30,
    min_observed_frames: int = 15,
    min_avg_bbox_area: float = 800,
) -> list[dict[str, Any]]:
    track_csv = Path(track_csv)
    if not track_csv.is_file():
        raise FileNotFoundError(f"Track CSV not found: {track_csv}")

    groups: dict[int, list[dict[str, str]]] = defaultdict(list)
    with track_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            groups[int(row["track_id"])].append(row)

    tubes: list[dict[str, Any]] = []
    for track_id, rows in groups.items():
        rows = sorted(rows, key=lambda r: int(r["frame_id"]))
        start_frame = int(rows[0]["frame_id"])
        end_frame = int(rows[-1]["frame_id"])
        duration = end_frame - start_frame + 1
        num_observed_frames = len(rows)
        avg_confidence = sum(float(r.get("conf", -1)) for r in rows) / len(rows)
        avg_area = sum(bbox_area(r) for r in rows) / len(rows)
        move_dist = movement_distance(rows)

        if duration < min_tube_duration:
            continue
        if num_observed_frames < min_observed_frames:
            continue
        if avg_area < min_avg_bbox_area:
            continue

        tubes.append(
            {
                "tube_id": int(track_id),
                "class_id": 1,
                "class_name": "person",
                "start_frame": start_frame,
                "end_frame": end_frame,
                "duration": duration,
                "num_observed_frames": num_observed_frames,
                "avg_confidence": round(avg_confidence, 4),
                "avg_bbox_area": round(avg_area, 2),
                "movement_distance": round(move_dist, 2),
                "frames": [
                    {
                        "frame_id": int(r["frame_id"]),
                        "bbox": [
                            int(float(r["x"])),
                            int(float(r["y"])),
                            int(float(r["w"])),
                            int(float(r["h"])),
                        ],
                        "conf": float(r.get("conf", -1)),
                    }
                    for r in rows
                ],
            }
        )

    return sorted(tubes, key=lambda t: t["tube_id"])


def _normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    min_v = min(values)
    max_v = max(values)
    if max_v == min_v:
        return [1.0 for _ in values]
    return [(v - min_v) / (max_v - min_v) for v in values]


def _normalize_earlier_is_better(values: list[float]) -> list[float]:
    if not values:
        return []
    min_v = min(values)
    max_v = max(values)
    if max_v == min_v:
        return [1.0 for _ in values]
    return [1.0 - ((v - min_v) / (max_v - min_v)) for v in values]


def _safe_conf(value: float) -> float:
    if value < 0:
        return 0.5
    return value


def _safe_density(num_observed_frames: float, duration: float) -> float:
    if duration <= 0:
        return 0.0
    return max(0.0, min(1.0, num_observed_frames / duration))


def rank_tubes(tubes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not tubes:
        return tubes

    durations = [float(t["duration"]) for t in tubes]
    start_frames = [float(t["start_frame"]) for t in tubes]
    areas = [float(t["avg_bbox_area"]) for t in tubes]
    movements = [float(t["movement_distance"]) for t in tubes]
    confidences = [_safe_conf(float(t["avg_confidence"])) for t in tubes]
    densities = [
        _safe_density(float(t["num_observed_frames"]), float(t["duration"]))
        for t in tubes
    ]

    duration_scores = _normalize(durations)
    temporal_scores = _normalize_earlier_is_better(start_frames)
    area_scores = _normalize(areas)
    movement_scores = _normalize(movements)
    confidence_scores = _normalize(confidences)
    density_scores = densities

    weights = {
        "duration": 0.25,
        "temporal": 0.20,
        "area": 0.15,
        "movement": 0.15,
        "confidence": 0.15,
        "density": 0.10,
    }

    for i, tube in enumerate(tubes):
        tube["duration_score"] = round(duration_scores[i], 4)
        tube["temporal_score"] = round(temporal_scores[i], 4)
        tube["area_score"] = round(area_scores[i], 4)
        tube["movement_score"] = round(movement_scores[i], 4)
        tube["confidence_score"] = round(confidence_scores[i], 4)
        tube["density_score"] = round(density_scores[i], 4)
        tube["ranking_weights"] = weights

        tube["importance_score"] = round(
            weights["duration"] * duration_scores[i]
            + weights["temporal"] * temporal_scores[i]
            + weights["area"] * area_scores[i]
            + weights["movement"] * movement_scores[i]
            + weights["confidence"] * confidence_scores[i]
            + weights["density"] * density_scores[i],
            4,
        )

    ranked = sorted(
        tubes,
        key=lambda t: (
            t["importance_score"],
            t["temporal_score"],
            -t["start_frame"],
        ),
        reverse=True,
    )

    for rank, tube in enumerate(ranked, start=1):
        tube["importance_rank"] = rank

    return ranked


def save_tubes_txt(tubes: list[dict[str, Any]], output_path: Path | str) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for tube in tubes:
            tube_id = tube["tube_id"]
            duration = tube["duration"]
            class_id = tube["class_id"]
            for fr in tube["frames"]:
                frame_id = fr["frame_id"]
                x, y, w, h = fr["bbox"]
                f.write(
                    f"{tube_id} {duration} {frame_id} {x} {y} {w} {h} {class_id}\n"
                )


def save_tubes_json(
    tubes: list[dict[str, Any]],
    output_path: Path | str,
    video_name: str,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "video_name": video_name,
        "class_mapping": {"1": "person"},
        "num_tubes": len(tubes),
        "tubes": tubes,
    }
    with output_path.open("w") as f:
        json.dump(data, f, indent=2)
