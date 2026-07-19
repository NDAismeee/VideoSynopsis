import json
import sys
import time
from pathlib import Path
from typing import Any

from io_utils import ensure_parent, setup_logging

logger = setup_logging("temporal_rearrangement")


def _flush_logs() -> None:
    for handler in logger.handlers:
        handler.flush()
    sys.stdout.flush()


def load_tubes_json(tube_json_path: Path | str) -> list[dict[str, Any]]:
    tube_json_path = Path(tube_json_path)
    if not tube_json_path.is_file():
        raise FileNotFoundError(f"Tube JSON not found: {tube_json_path}")

    with tube_json_path.open("r") as f:
        data = json.load(f)

    tubes = data.get("tubes", [])
    if not isinstance(tubes, list):
        raise ValueError(f"Invalid tube JSON format: {tube_json_path}")

    return tubes


def bbox_iou(
    box_a: list[int] | tuple[int, int, int, int],
    box_b: list[int] | tuple[int, int, int, int],
) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    ax2 = ax + aw
    ay2 = ay + ah
    bx2 = bx + bw
    by2 = by + bh

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0, aw) * max(0, ah)
    area_b = max(0, bw) * max(0, bh)
    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0
    return inter_area / union


def build_frame_lookup(tube: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(fr["frame_id"]): fr for fr in tube.get("frames", [])}


def get_bbox_at_synopsis_frame(
    tube: dict[str, Any],
    frame_lookup: dict[int, dict[str, Any]],
    synopsis_frame: int,
    synopsis_start_frame: int,
) -> list[int] | None:
    original_start = int(tube["start_frame"])
    offset = synopsis_frame - synopsis_start_frame
    original_frame = original_start + offset

    fr = frame_lookup.get(original_frame)
    if fr is None:
        return None
    return fr["bbox"]


def soft_frame_collision(iou: float, iou_threshold: float) -> float:
    if not 0.0 <= iou_threshold < 1.0:
        raise ValueError("iou_threshold must be in [0, 1)")
    if iou <= iou_threshold:
        return 0.0
    return (iou - iou_threshold) / (1.0 - iou_threshold)


def compute_soft_collision_for_candidate(
    candidate_tube: dict[str, Any],
    candidate_start: int,
    scheduled_items: list[dict[str, Any]],
    tubes_by_id: dict[int, dict[str, Any]],
    lookups_by_id: dict[int, dict[int, dict[str, Any]]],
    iou_threshold: float,
    sample_stride: int,
) -> dict[str, float | int]:
    candidate_duration = int(candidate_tube["duration"])
    candidate_end = candidate_start + candidate_duration - 1
    candidate_id = int(candidate_tube["tube_id"])
    candidate_lookup = lookups_by_id[candidate_id]

    total_soft_collision = 0.0
    total_valid_comparisons = 0
    max_pair_collision = 0.0
    max_frame_iou = 0.0
    num_overlapping_pairs = 0

    for item in scheduled_items:
        other_id = int(item["tube_id"])
        other_tube = tubes_by_id[other_id]
        other_lookup = lookups_by_id[other_id]
        other_start = int(item["synopsis_start_frame"])
        other_end = int(item["synopsis_end_frame"])

        overlap_start = max(candidate_start, other_start)
        overlap_end = min(candidate_end, other_end)

        if overlap_start > overlap_end:
            continue

        pair_soft_sum = 0.0
        pair_valid_frames = 0

        for syn_frame in range(
            overlap_start,
            overlap_end + 1,
            sample_stride,
        ):
            candidate_bbox = get_bbox_at_synopsis_frame(
                candidate_tube,
                candidate_lookup,
                syn_frame,
                candidate_start,
            )
            other_bbox = get_bbox_at_synopsis_frame(
                other_tube,
                other_lookup,
                syn_frame,
                other_start,
            )

            if candidate_bbox is None or other_bbox is None:
                continue

            iou = bbox_iou(candidate_bbox, other_bbox)
            frame_cost = soft_frame_collision(iou, iou_threshold)

            pair_soft_sum += frame_cost
            pair_valid_frames += 1
            max_frame_iou = max(max_frame_iou, iou)

        if pair_valid_frames == 0:
            continue

        pair_collision = pair_soft_sum / pair_valid_frames
        max_pair_collision = max(
            max_pair_collision,
            pair_collision,
        )
        num_overlapping_pairs += 1

        total_soft_collision += pair_soft_sum
        total_valid_comparisons += pair_valid_frames

    collision_cost = (
        total_soft_collision / total_valid_comparisons
        if total_valid_comparisons > 0
        else 0.0
    )

    return {
        "collision_cost": collision_cost,
        "max_pair_collision": max_pair_collision,
        "max_frame_iou": max_frame_iou,
        "total_soft_collision": total_soft_collision,
        "num_valid_comparisons": total_valid_comparisons,
        "num_overlapping_pairs": num_overlapping_pairs,
    }


def compute_temporal_cost(
    candidate_start: int,
    desired_start: int,
    target_frames: int,
) -> float:
    return abs(candidate_start - desired_start) / max(1, target_frames)


def compute_candidate_order_cost(
    candidate_tube: dict[str, Any],
    candidate_start: int,
    scheduled_items: list[dict[str, Any]],
    tubes_by_id: dict[int, dict[str, Any]],
    target_frames: int,
) -> float:
    if not scheduled_items:
        return 0.0

    original_i = int(candidate_tube["start_frame"])
    total_penalty = 0.0
    compared = 0

    for item in scheduled_items:
        other = tubes_by_id[int(item["tube_id"])]
        original_j = int(other["start_frame"])
        synopsis_j = int(item["synopsis_start_frame"])

        if original_i < original_j:
            violation = max(0, candidate_start - synopsis_j)
        elif original_i > original_j:
            violation = max(0, synopsis_j - candidate_start)
        else:
            violation = 0

        total_penalty += violation / max(1, target_frames)
        compared += 1

    return total_penalty / max(1, compared)


def compute_incremental_length_cost(
    candidate_start: int,
    duration: int,
    scheduled_items: list[dict[str, Any]],
    target_frames: int,
) -> float:
    current_end = get_current_synopsis_end(scheduled_items)
    candidate_end = candidate_start + duration - 1
    length_increase = max(0, candidate_end - current_end)
    return length_increase / max(1, target_frames)


def compute_candidate_crowding_cost(
    candidate_start: int,
    duration: int,
    scheduled_items: list[dict[str, Any]],
    max_concurrent_tubes: int,
    sample_stride: int,
) -> float:
    candidate_end = candidate_start + duration - 1
    penalties = []

    for syn_frame in range(
        candidate_start,
        candidate_end + 1,
        sample_stride,
    ):
        active_others = sum(
            int(item["synopsis_start_frame"])
            <= syn_frame
            <= int(item["synopsis_end_frame"])
            for item in scheduled_items
        )
        active_after_placement = active_others + 1
        excess = max(
            0,
            active_after_placement - max_concurrent_tubes,
        )
        penalties.append(
            excess / max(1, max_concurrent_tubes)
        )

    return sum(penalties) / max(1, len(penalties))


def compute_placement_cost(
    candidate_tube: dict[str, Any],
    candidate_start: int,
    desired_start: int,
    scheduled_items: list[dict[str, Any]],
    tubes_by_id: dict[int, dict[str, Any]],
    lookups_by_id: dict[int, dict[int, dict[str, Any]]],
    target_frames: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    collision = compute_soft_collision_for_candidate(
        candidate_tube=candidate_tube,
        candidate_start=candidate_start,
        scheduled_items=scheduled_items,
        tubes_by_id=tubes_by_id,
        lookups_by_id=lookups_by_id,
        iou_threshold=config["iou_threshold"],
        sample_stride=config["sample_stride"],
    )

    violates_hard_constraint = (
        collision["max_pair_collision"]
        > config["hard_pair_collision_limit"]
        or collision["max_frame_iou"]
        > config["hard_frame_iou_limit"]
    )

    if violates_hard_constraint:
        return {
            "is_valid": False,
            "total_cost": float("inf"),
            "collision": collision,
        }

    temporal_cost = compute_temporal_cost(
        candidate_start, desired_start, target_frames
    )
    order_cost = compute_candidate_order_cost(
        candidate_tube,
        candidate_start,
        scheduled_items,
        tubes_by_id,
        target_frames,
    )
    length_cost = compute_incremental_length_cost(
        candidate_start,
        int(candidate_tube["duration"]),
        scheduled_items,
        target_frames,
    )
    crowding_cost = compute_candidate_crowding_cost(
        candidate_start,
        int(candidate_tube["duration"]),
        scheduled_items,
        config["max_concurrent_tubes"],
        config["sample_stride"],
    )

    total_cost = (
        config["lambda_collision"] * collision["collision_cost"]
        + config["lambda_temporal"] * temporal_cost
        + config["lambda_order"] * order_cost
        + config["lambda_length"] * length_cost
        + config["lambda_crowding"] * crowding_cost
    )

    return {
        "is_valid": True,
        "total_cost": total_cost,
        "collision_cost": collision["collision_cost"],
        "max_pair_collision": collision["max_pair_collision"],
        "max_frame_iou": collision["max_frame_iou"],
        "temporal_cost": temporal_cost,
        "order_cost": order_cost,
        "length_cost": length_cost,
        "crowding_cost": crowding_cost,
        "num_valid_collision_comparisons": collision["num_valid_comparisons"],
    }


def compute_collision_score(
    candidate_tube: dict[str, Any],
    candidate_start: int,
    scheduled_items: list[dict[str, Any]],
    tubes_by_id: dict[int, dict[str, Any]],
    lookups_by_id: dict[int, dict[int, dict[str, Any]]],
    iou_threshold: float = 0.3,
    sample_stride: int = 5,
) -> float:
    candidate_duration = int(candidate_tube["duration"])
    candidate_end = candidate_start + candidate_duration - 1
    candidate_lookup = lookups_by_id[int(candidate_tube["tube_id"])]

    total_checked = 0
    collision_count = 0

    for item in scheduled_items:
        other_tube_id = int(item["tube_id"])
        other_tube = tubes_by_id[other_tube_id]
        other_lookup = lookups_by_id[other_tube_id]
        other_start = int(item["synopsis_start_frame"])
        other_end = int(item["synopsis_end_frame"])

        overlap_start = max(candidate_start, other_start)
        overlap_end = min(candidate_end, other_end)

        if overlap_start > overlap_end:
            continue

        for syn_frame in range(overlap_start, overlap_end + 1, sample_stride):
            cand_bbox = get_bbox_at_synopsis_frame(
                candidate_tube,
                candidate_lookup,
                syn_frame,
                candidate_start,
            )
            other_bbox = get_bbox_at_synopsis_frame(
                other_tube,
                other_lookup,
                syn_frame,
                other_start,
            )

            if cand_bbox is None or other_bbox is None:
                continue

            total_checked += 1
            if bbox_iou(cand_bbox, other_bbox) > iou_threshold:
                collision_count += 1

    if total_checked == 0:
        return 0.0
    return collision_count / total_checked


def get_current_synopsis_end(scheduled_items: list[dict[str, Any]]) -> int:
    if not scheduled_items:
        return -1
    return max(int(item["synopsis_end_frame"]) for item in scheduled_items)


def compute_timeline_metadata(
    tubes: list[dict[str, Any]],
    compression_ratio: float,
) -> dict[str, int | float]:
    if not tubes:
        return {
            "activity_start": 0,
            "activity_end": 0,
            "activity_frames": 0,
            "target_synopsis_frames": 1,
            "compression_ratio": compression_ratio,
        }

    activity_start = min(int(tube["start_frame"]) for tube in tubes)
    activity_end = max(int(tube["end_frame"]) for tube in tubes)
    activity_frames = activity_end - activity_start + 1
    target_synopsis_frames = max(
        1, round(activity_frames * compression_ratio)
    )

    return {
        "activity_start": activity_start,
        "activity_end": activity_end,
        "activity_frames": activity_frames,
        "target_synopsis_frames": target_synopsis_frames,
        "compression_ratio": compression_ratio,
    }


def compute_desired_start(
    tube: dict[str, Any],
    activity_start: int,
    compression_ratio: float,
) -> int:
    return round(
        (int(tube["start_frame"]) - activity_start) * compression_ratio
    )


def generate_candidate_starts(
    desired_start: int,
    scheduled_items: list[dict[str, Any]],
    search_radius: int,
    placement_step: int,
    append_gap: int,
) -> list[int]:
    candidates = {max(0, desired_start), 0}

    for delta in range(
        placement_step,
        search_radius + 1,
        placement_step,
    ):
        candidates.add(max(0, desired_start - delta))
        candidates.add(desired_start + delta)

    current_end = get_current_synopsis_end(scheduled_items)
    if current_end >= 0:
        candidates.add(current_end + 1 + append_gap)

    for item in scheduled_items:
        candidates.add(int(item["synopsis_start_frame"]))
        candidates.add(int(item["synopsis_end_frame"]) + 1 + append_gap)

    return sorted(
        candidates,
        key=lambda start: (abs(start - desired_start), start),
    )


def validate_scheduler_config(config: dict[str, Any]) -> None:
    compression_ratio = config["compression_ratio"]
    if not 0 < compression_ratio <= 1:
        raise ValueError("compression_ratio must be in (0, 1]")

    if config["placement_step"] <= 0:
        raise ValueError("placement_step must be positive")
    if config["search_radius"] < 0:
        raise ValueError("search_radius must be >= 0")
    if config["sample_stride"] <= 0:
        raise ValueError("sample_stride must be positive")

    iou_threshold = config["iou_threshold"]
    if not 0 <= iou_threshold < 1:
        raise ValueError("iou_threshold must be in [0, 1)")

    if not 0 <= config["hard_pair_collision_limit"] <= 1:
        raise ValueError("hard_pair_collision_limit must be in [0, 1]")
    if not 0 <= config["hard_frame_iou_limit"] <= 1:
        raise ValueError("hard_frame_iou_limit must be in [0, 1]")

    if config["max_concurrent_tubes"] <= 0:
        raise ValueError("max_concurrent_tubes must be positive")
    if config["local_search_iterations"] < 0:
        raise ValueError("local_search_iterations must be >= 0")
    if config["local_search_radius"] < 0:
        raise ValueError("local_search_radius must be >= 0")
    if config["local_search_step"] <= 0:
        raise ValueError("local_search_step must be positive")

    lambda_sum = (
        config["lambda_collision"]
        + config["lambda_temporal"]
        + config["lambda_order"]
        + config["lambda_length"]
        + config["lambda_crowding"]
    )
    if lambda_sum <= 0:
        raise ValueError("sum of lambda weights must be positive")

    for key in (
        "lambda_collision",
        "lambda_temporal",
        "lambda_order",
        "lambda_length",
        "lambda_crowding",
    ):
        if config[key] < 0:
            raise ValueError(f"{key} must be >= 0")


def schedule_tubes_time_aware(
    tubes: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[
    list[dict[str, Any]],
    dict[str, int | float],
    dict[int, dict[str, Any]],
    dict[int, dict[int, dict[str, Any]]],
]:
    validate_scheduler_config(config)

    ranked_tubes = sorted(
        tubes,
        key=lambda tube: (
            float(tube.get("importance_score", 0.0)),
            -int(tube["start_frame"]),
        ),
        reverse=True,
    )

    timeline = compute_timeline_metadata(
        ranked_tubes,
        config["compression_ratio"],
    )

    tubes_by_id = {int(tube["tube_id"]): tube for tube in ranked_tubes}
    lookups_by_id = {
        int(tube["tube_id"]): build_frame_lookup(tube)
        for tube in ranked_tubes
    }

    scheduled: list[dict[str, Any]] = []
    target_frames = int(timeline["target_synopsis_frames"])
    total_tubes = len(ranked_tubes)

    logger.info(
        "Initial scheduling: %d tubes | target_synopsis_frames=%d | "
        "search_radius=%d | placement_step=%d",
        total_tubes,
        target_frames,
        config["search_radius"],
        config["placement_step"],
    )
    _flush_logs()

    schedule_t0 = time.perf_counter()

    for idx, tube in enumerate(ranked_tubes, start=1):
        desired_start = compute_desired_start(
            tube,
            int(timeline["activity_start"]),
            float(timeline["compression_ratio"]),
        )

        candidate_starts = generate_candidate_starts(
            desired_start=desired_start,
            scheduled_items=scheduled,
            search_radius=config["search_radius"],
            placement_step=config["placement_step"],
            append_gap=config["append_gap"],
        )

        evaluated: list[tuple[int, dict[str, Any]]] = []
        for candidate_start in candidate_starts:
            result = compute_placement_cost(
                candidate_tube=tube,
                candidate_start=candidate_start,
                desired_start=desired_start,
                scheduled_items=scheduled,
                tubes_by_id=tubes_by_id,
                lookups_by_id=lookups_by_id,
                target_frames=target_frames,
                config=config,
            )
            if result["is_valid"]:
                evaluated.append((candidate_start, result))

        if not evaluated:
            raise RuntimeError(
                f"No valid placement for tube {tube['tube_id']}"
            )

        best_start, best_result = min(
            evaluated,
            key=lambda item: (
                item[1]["total_cost"],
                item[1]["collision_cost"],
                item[1]["temporal_cost"],
                item[0],
            ),
        )

        duration = int(tube["duration"])
        scheduled.append(
            {
                "tube_id": int(tube["tube_id"]),
                "original_start_frame": int(tube["start_frame"]),
                "original_end_frame": int(tube["end_frame"]),
                "duration": duration,
                "num_observed_frames": int(
                    tube.get("num_observed_frames", duration)
                ),
                "desired_start_frame": desired_start,
                "synopsis_start_frame": best_start,
                "synopsis_end_frame": best_start + duration - 1,
                "importance_score": float(
                    tube.get("importance_score", 0.0)
                ),
                "importance_rank": int(
                    tube.get("importance_rank", -1)
                ),
                "placement_cost": best_result["total_cost"],
                "placement_cost_breakdown": best_result,
            }
        )

        if idx == 1 or idx % 5 == 0 or idx == total_tubes:
            elapsed = time.perf_counter() - schedule_t0
            rate = idx / elapsed if elapsed > 0 else 0.0
            eta = (total_tubes - idx) / rate if rate > 0 else 0.0
            logger.info(
                "Scheduled %d/%d | tube_id=%d rank=%s | desired=%d -> %d | "
                "candidates=%d valid=%d | cost=%.4f | %.1fs elapsed ETA %.0fs",
                idx,
                total_tubes,
                int(tube["tube_id"]),
                tube.get("importance_rank", -1),
                desired_start,
                best_start,
                len(candidate_starts),
                len(evaluated),
                best_result["total_cost"],
                elapsed,
                eta,
            )
            _flush_logs()

    logger.info(
        "Initial scheduling done: %d tubes in %.1fs",
        total_tubes,
        time.perf_counter() - schedule_t0,
    )
    _flush_logs()

    return scheduled, timeline, tubes_by_id, lookups_by_id


def compute_global_schedule_cost(
    scheduled_items: list[dict[str, Any]],
    tubes_by_id: dict[int, dict[str, Any]],
    lookups_by_id: dict[int, dict[int, dict[str, Any]]],
    target_frames: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    if not scheduled_items:
        return {
            "total_cost": 0.0,
            "collision_cost": 0.0,
            "temporal_cost": 0.0,
            "order_cost": 0.0,
            "length_cost": 0.0,
            "crowding_cost": 0.0,
            "max_pair_collision": 0.0,
            "max_frame_iou": 0.0,
            "synopsis_num_frames": 0,
        }

    total_soft_collision = 0.0
    total_valid_comparisons = 0
    max_pair_collision = 0.0
    max_frame_iou = 0.0

    n = len(scheduled_items)
    for i in range(n):
        item_i = scheduled_items[i]
        tube_i = tubes_by_id[int(item_i["tube_id"])]
        start_i = int(item_i["synopsis_start_frame"])
        end_i = int(item_i["synopsis_end_frame"])
        lookup_i = lookups_by_id[int(item_i["tube_id"])]

        for j in range(i + 1, n):
            item_j = scheduled_items[j]
            tube_j = tubes_by_id[int(item_j["tube_id"])]
            start_j = int(item_j["synopsis_start_frame"])
            end_j = int(item_j["synopsis_end_frame"])
            lookup_j = lookups_by_id[int(item_j["tube_id"])]

            overlap_start = max(start_i, start_j)
            overlap_end = min(end_i, end_j)
            if overlap_start > overlap_end:
                continue

            pair_soft_sum = 0.0
            pair_valid_frames = 0

            for syn_frame in range(
                overlap_start,
                overlap_end + 1,
                config["sample_stride"],
            ):
                bbox_i = get_bbox_at_synopsis_frame(
                    tube_i, lookup_i, syn_frame, start_i
                )
                bbox_j = get_bbox_at_synopsis_frame(
                    tube_j, lookup_j, syn_frame, start_j
                )
                if bbox_i is None or bbox_j is None:
                    continue

                iou = bbox_iou(bbox_i, bbox_j)
                frame_cost = soft_frame_collision(
                    iou, config["iou_threshold"]
                )
                pair_soft_sum += frame_cost
                pair_valid_frames += 1
                max_frame_iou = max(max_frame_iou, iou)

            if pair_valid_frames == 0:
                continue

            pair_collision = pair_soft_sum / pair_valid_frames
            max_pair_collision = max(max_pair_collision, pair_collision)
            total_soft_collision += pair_soft_sum
            total_valid_comparisons += pair_valid_frames

    collision_cost = (
        total_soft_collision / total_valid_comparisons
        if total_valid_comparisons > 0
        else 0.0
    )

    temporal_costs = [
        abs(
            int(item["synopsis_start_frame"])
            - int(item.get("desired_start_frame", item["synopsis_start_frame"]))
        )
        / max(1, target_frames)
        for item in scheduled_items
    ]
    temporal_cost = sum(temporal_costs) / max(1, len(temporal_costs))

    order_penalties: list[float] = []
    for i in range(n):
        tube_i = tubes_by_id[int(scheduled_items[i]["tube_id"])]
        orig_i = int(tube_i["start_frame"])
        syn_i = int(scheduled_items[i]["synopsis_start_frame"])
        for j in range(i + 1, n):
            tube_j = tubes_by_id[int(scheduled_items[j]["tube_id"])]
            orig_j = int(tube_j["start_frame"])
            syn_j = int(scheduled_items[j]["synopsis_start_frame"])
            if orig_i < orig_j:
                violation = max(0, syn_i - syn_j)
            elif orig_i > orig_j:
                violation = max(0, syn_j - syn_i)
            else:
                violation = 0
            order_penalties.append(violation / max(1, target_frames))
    order_cost = (
        sum(order_penalties) / max(1, len(order_penalties))
        if order_penalties
        else 0.0
    )

    min_start = min(
        int(item["synopsis_start_frame"]) for item in scheduled_items
    )
    max_end = max(
        int(item["synopsis_end_frame"]) for item in scheduled_items
    )
    synopsis_num_frames = max_end - min_start + 1
    length_cost = synopsis_num_frames / max(1, target_frames)

    crowding_penalties: list[float] = []
    for syn_frame in range(
        min_start,
        max_end + 1,
        config["sample_stride"],
    ):
        active = sum(
            int(item["synopsis_start_frame"])
            <= syn_frame
            <= int(item["synopsis_end_frame"])
            for item in scheduled_items
        )
        excess = max(0, active - config["max_concurrent_tubes"])
        crowding_penalties.append(
            excess / max(1, config["max_concurrent_tubes"])
        )
    crowding_cost = sum(crowding_penalties) / max(
        1, len(crowding_penalties)
    )

    total_cost = (
        config["lambda_collision"] * collision_cost
        + config["lambda_temporal"] * temporal_cost
        + config["lambda_order"] * order_cost
        + config["lambda_length"] * length_cost
        + config["lambda_crowding"] * crowding_cost
    )

    return {
        "total_cost": total_cost,
        "collision_cost": collision_cost,
        "temporal_cost": temporal_cost,
        "order_cost": order_cost,
        "length_cost": length_cost,
        "crowding_cost": crowding_cost,
        "max_pair_collision": max_pair_collision,
        "max_frame_iou": max_frame_iou,
        "synopsis_num_frames": synopsis_num_frames,
    }


def generate_local_candidates(
    current_start: int,
    radius: int,
    step: int,
) -> list[int]:
    candidates = {
        max(0, current_start + delta)
        for delta in range(-radius, radius + 1, step)
    }
    return sorted(
        candidates,
        key=lambda start: (abs(start - current_start), start),
    )


def move_schedule_item(
    scheduled_items: list[dict[str, Any]],
    tube_id: int,
    new_start: int,
) -> list[dict[str, Any]]:
    moved: list[dict[str, Any]] = []

    for item in scheduled_items:
        new_item = dict(item)
        if int(new_item["tube_id"]) == tube_id:
            duration = int(new_item["duration"])
            new_item["synopsis_start_frame"] = int(new_start)
            new_item["synopsis_end_frame"] = int(new_start + duration - 1)
        moved.append(new_item)

    return moved


def refine_schedule_local_search(
    scheduled_items: list[dict[str, Any]],
    tubes_by_id: dict[int, dict[str, Any]],
    lookups_by_id: dict[int, dict[int, dict[str, Any]]],
    target_frames: int,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, int]]:
    current_schedule = [dict(item) for item in scheduled_items]
    current_result = compute_global_schedule_cost(
        current_schedule,
        tubes_by_id,
        lookups_by_id,
        target_frames,
        config,
    )

    passes_run = 0
    accepted_moves = 0
    total_tubes = len(current_schedule)
    max_passes = int(config["local_search_iterations"])

    logger.info(
        "Local search: %d tubes | max_passes=%d | radius=%d | step=%d | "
        "initial_global_cost=%.4f",
        total_tubes,
        max_passes,
        config["local_search_radius"],
        config["local_search_step"],
        current_result["total_cost"],
    )
    _flush_logs()

    search_t0 = time.perf_counter()

    for _ in range(max_passes):
        passes_run += 1
        improved_in_pass = False
        pass_t0 = time.perf_counter()

        logger.info("Local search pass %d/%d started", passes_run, max_passes)
        _flush_logs()

        tube_order = sorted(
            current_schedule,
            key=lambda item: int(item["importance_rank"]),
        )

        for tube_idx, item in enumerate(tube_order, start=1):
            tube_id = int(item["tube_id"])
            current_start = int(item["synopsis_start_frame"])

            candidates = generate_local_candidates(
                current_start=current_start,
                radius=config["local_search_radius"],
                step=config["local_search_step"],
            )

            best_schedule = None
            best_result = current_result

            for candidate_start in candidates:
                if candidate_start == current_start:
                    continue

                candidate_schedule = move_schedule_item(
                    current_schedule,
                    tube_id,
                    candidate_start,
                )

                candidate_result = compute_global_schedule_cost(
                    candidate_schedule,
                    tubes_by_id,
                    lookups_by_id,
                    target_frames,
                    config,
                )

                violates_hard_constraint = (
                    candidate_result["max_pair_collision"]
                    > config["hard_pair_collision_limit"]
                    or candidate_result["max_frame_iou"]
                    > config["hard_frame_iou_limit"]
                )
                if violates_hard_constraint:
                    continue

                if (
                    candidate_result["total_cost"]
                    < best_result["total_cost"]
                    - config["improvement_epsilon"]
                ):
                    best_schedule = candidate_schedule
                    best_result = candidate_result

            if best_schedule is not None:
                new_start = int(
                    next(
                        i["synopsis_start_frame"]
                        for i in best_schedule
                        if int(i["tube_id"]) == tube_id
                    )
                )
                old_cost = current_result["total_cost"]
                current_schedule = best_schedule
                current_result = best_result
                improved_in_pass = True
                accepted_moves += 1
                logger.info(
                    "Pass %d | tube_id=%d | %d -> %d | global cost %.4f -> %.4f",
                    passes_run,
                    tube_id,
                    current_start,
                    new_start,
                    old_cost,
                    best_result["total_cost"],
                )
                _flush_logs()

            elif tube_idx == 1 or tube_idx % 20 == 0 or tube_idx == total_tubes:
                logger.info(
                    "Pass %d | checking tube %d/%d (id=%d) | global_cost=%.4f",
                    passes_run,
                    tube_idx,
                    total_tubes,
                    tube_id,
                    current_result["total_cost"],
                )
                _flush_logs()

        logger.info(
            "Local search pass %d/%d done in %.1fs | improved=%s | "
            "accepted_moves=%d | global_cost=%.4f",
            passes_run,
            max_passes,
            time.perf_counter() - pass_t0,
            improved_in_pass,
            accepted_moves,
            current_result["total_cost"],
        )
        _flush_logs()

        if not improved_in_pass:
            break

    logger.info(
        "Local search finished: %d passes | %d moves accepted | %.1fs total | "
        "final_global_cost=%.4f",
        passes_run,
        accepted_moves,
        time.perf_counter() - search_t0,
        current_result["total_cost"],
    )
    _flush_logs()

    return current_schedule, current_result, {
        "passes_run": passes_run,
        "accepted_moves": accepted_moves,
    }


def normalize_schedule_start(
    scheduled_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not scheduled_items:
        return []

    shift = min(
        int(item["synopsis_start_frame"]) for item in scheduled_items
    )

    normalized: list[dict[str, Any]] = []
    for item in scheduled_items:
        new_item = dict(item)
        new_item["synopsis_start_frame"] -= shift
        new_item["synopsis_end_frame"] -= shift
        if "desired_start_frame" in new_item:
            new_item["desired_start_frame"] = (
                int(new_item["desired_start_frame"]) - shift
            )
        normalized.append(new_item)

    return normalized


def build_scheduler_config(
    compression_ratio: float = 0.30,
    placement_step: int = 5,
    search_radius: int = 200,
    sample_stride: int = 5,
    append_gap: int = 0,
    iou_threshold: float = 0.30,
    hard_pair_collision_limit: float = 0.40,
    hard_frame_iou_limit: float = 0.85,
    lambda_collision: float = 10.0,
    lambda_temporal: float = 2.0,
    lambda_order: float = 2.0,
    lambda_length: float = 1.0,
    lambda_crowding: float = 1.0,
    max_concurrent_tubes: int = 3,
    local_search_iterations: int = 10,
    local_search_radius: int = 30,
    local_search_step: int = 5,
    improvement_epsilon: float = 1e-6,
) -> dict[str, Any]:
    return {
        "compression_ratio": compression_ratio,
        "placement_step": placement_step,
        "search_radius": search_radius,
        "sample_stride": sample_stride,
        "append_gap": append_gap,
        "iou_threshold": iou_threshold,
        "hard_pair_collision_limit": hard_pair_collision_limit,
        "hard_frame_iou_limit": hard_frame_iou_limit,
        "lambda_collision": lambda_collision,
        "lambda_temporal": lambda_temporal,
        "lambda_order": lambda_order,
        "lambda_length": lambda_length,
        "lambda_crowding": lambda_crowding,
        "max_concurrent_tubes": max_concurrent_tubes,
        "local_search_iterations": local_search_iterations,
        "local_search_radius": local_search_radius,
        "local_search_step": local_search_step,
        "improvement_epsilon": improvement_epsilon,
    }


def schedule_tubes_time_aware_local_search(
    tubes: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    total_tubes = len(tubes)
    logger.info(
        "Temporal rearrangement started: %d tubes | compression_ratio=%.2f",
        total_tubes,
        config["compression_ratio"],
    )
    _flush_logs()

    pipeline_t0 = time.perf_counter()

    initial_schedule, timeline, tubes_by_id, lookups_by_id = (
        schedule_tubes_time_aware(tubes, config)
    )

    target_frames = int(timeline["target_synopsis_frames"])

    logger.info("Computing initial global cost...")
    _flush_logs()

    initial_global_cost = compute_global_schedule_cost(
        initial_schedule,
        tubes_by_id,
        lookups_by_id,
        target_frames,
        config,
    )

    logger.info(
        "Initial global cost: %.4f | synopsis_frames=%d",
        initial_global_cost["total_cost"],
        initial_global_cost["synopsis_num_frames"],
    )
    _flush_logs()

    refined_schedule, _, search_stats = refine_schedule_local_search(
        initial_schedule,
        tubes_by_id,
        lookups_by_id,
        target_frames,
        config,
    )

    logger.info("Normalizing schedule to frame 0...")
    _flush_logs()

    refined_schedule = normalize_schedule_start(refined_schedule)

    logger.info("Computing final global cost...")
    _flush_logs()

    final_global_cost = compute_global_schedule_cost(
        refined_schedule,
        tubes_by_id,
        lookups_by_id,
        target_frames,
        config,
    )

    synopsis_num_frames = (
        max(int(item["synopsis_end_frame"]) for item in refined_schedule) + 1
        if refined_schedule
        else 0
    )

    activity_frames = int(timeline["activity_frames"])

    logger.info(
        "Temporal rearrangement done in %.1fs | synopsis_frames=%d | "
        "actual_compression=%.3f | cost %.4f -> %.4f | moves=%d",
        time.perf_counter() - pipeline_t0,
        synopsis_num_frames,
        synopsis_num_frames / max(1, activity_frames),
        initial_global_cost["total_cost"],
        final_global_cost["total_cost"],
        search_stats["accepted_moves"],
    )
    _flush_logs()

    return {
        "algorithm": "time_aware_weighted_greedy_local_search",
        "params": config,
        **timeline,
        "num_scheduled_tubes": len(refined_schedule),
        "synopsis_num_frames": synopsis_num_frames,
        "actual_compression_ratio": (
            synopsis_num_frames / max(1, activity_frames)
        ),
        "initial_global_cost": initial_global_cost,
        "final_global_cost": final_global_cost,
        "local_search": search_stats,
        "schedule": refined_schedule,
    }


def schedule_tubes_greedy(
    tubes: list[dict[str, Any]],
    placement_step: int = 5,
    iou_threshold: float = 0.3,
    max_collision_score: float = 0.05,
    sample_stride: int = 5,
    append_gap: int = 0,
    max_search_extra_frames: int = 500,
) -> dict[str, Any]:
    if placement_step <= 0:
        raise ValueError("placement_step must be positive")
    if sample_stride <= 0:
        raise ValueError("sample_stride must be positive")

    ranked_tubes = sorted(
        tubes,
        key=lambda t: float(t.get("importance_score", 0.0)),
        reverse=True,
    )

    tubes_by_id = {int(t["tube_id"]): t for t in ranked_tubes}
    lookups_by_id = {int(t["tube_id"]): build_frame_lookup(t) for t in ranked_tubes}

    scheduled: list[dict[str, Any]] = []

    for tube in ranked_tubes:
        tube_id = int(tube["tube_id"])
        duration = int(tube["duration"])

        current_end = get_current_synopsis_end(scheduled)
        search_limit = max(0, current_end + max_search_extra_frames)

        best_start = None
        best_collision = None

        for candidate_start in range(0, search_limit + 1, placement_step):
            collision_score = compute_collision_score(
                candidate_tube=tube,
                candidate_start=candidate_start,
                scheduled_items=scheduled,
                tubes_by_id=tubes_by_id,
                lookups_by_id=lookups_by_id,
                iou_threshold=iou_threshold,
                sample_stride=sample_stride,
            )

            if collision_score <= max_collision_score:
                best_start = candidate_start
                best_collision = collision_score
                break

        if best_start is None:
            best_start = current_end + 1 + append_gap
            best_collision = 0.0

        scheduled.append(
            {
                "tube_id": tube_id,
                "original_start_frame": int(tube["start_frame"]),
                "original_end_frame": int(tube["end_frame"]),
                "duration": duration,
                "num_observed_frames": int(tube.get("num_observed_frames", duration)),
                "synopsis_start_frame": int(best_start),
                "synopsis_end_frame": int(best_start + duration - 1),
                "importance_score": float(tube.get("importance_score", 0.0)),
                "importance_rank": int(tube.get("importance_rank", -1)),
                "collision_score_at_placement": round(float(best_collision), 4),
            }
        )

    synopsis_num_frames = 0
    if scheduled:
        synopsis_num_frames = max(item["synopsis_end_frame"] for item in scheduled) + 1

    return {
        "algorithm": "greedy_collision_aware_first_fit",
        "params": {
            "placement_step": placement_step,
            "iou_threshold": iou_threshold,
            "max_collision_score": max_collision_score,
            "sample_stride": sample_stride,
            "append_gap": append_gap,
            "max_search_extra_frames": max_search_extra_frames,
        },
        "num_scheduled_tubes": len(scheduled),
        "synopsis_num_frames": synopsis_num_frames,
        "schedule": scheduled,
    }


def save_schedule_json(
    schedule: dict[str, Any],
    output_path: Path | str,
    video_name: str,
) -> None:
    output_path = Path(output_path)
    ensure_parent(output_path)

    payload = {
        "video_name": video_name,
        **schedule,
    }

    with output_path.open("w") as f:
        json.dump(payload, f, indent=2)

    logger.info(
        "Saved tube schedule: %s | %d tubes | %d synopsis frames",
        output_path,
        payload["num_scheduled_tubes"],
        payload["synopsis_num_frames"],
    )


def run_temporal_rearrangement(
    tube_json_path: Path | str,
    output_schedule_path: Path | str,
    video_name: str,
    compression_ratio: float = 0.30,
    placement_step: int = 5,
    search_radius: int = 200,
    sample_stride: int = 5,
    append_gap: int = 0,
    iou_threshold: float = 0.30,
    hard_pair_collision_limit: float = 0.40,
    hard_frame_iou_limit: float = 0.85,
    lambda_collision: float = 10.0,
    lambda_temporal: float = 2.0,
    lambda_order: float = 2.0,
    lambda_length: float = 1.0,
    lambda_crowding: float = 1.0,
    max_concurrent_tubes: int = 3,
    local_search_iterations: int = 10,
    local_search_radius: int = 30,
    local_search_step: int = 5,
    improvement_epsilon: float = 1e-6,
) -> dict[str, Any]:
    tubes = load_tubes_json(tube_json_path)

    config = build_scheduler_config(
        compression_ratio=compression_ratio,
        placement_step=placement_step,
        search_radius=search_radius,
        sample_stride=sample_stride,
        append_gap=append_gap,
        iou_threshold=iou_threshold,
        hard_pair_collision_limit=hard_pair_collision_limit,
        hard_frame_iou_limit=hard_frame_iou_limit,
        lambda_collision=lambda_collision,
        lambda_temporal=lambda_temporal,
        lambda_order=lambda_order,
        lambda_length=lambda_length,
        lambda_crowding=lambda_crowding,
        max_concurrent_tubes=max_concurrent_tubes,
        local_search_iterations=local_search_iterations,
        local_search_radius=local_search_radius,
        local_search_step=local_search_step,
        improvement_epsilon=improvement_epsilon,
    )

    schedule = schedule_tubes_time_aware_local_search(
        tubes=tubes,
        config=config,
    )

    save_schedule_json(schedule, output_schedule_path, video_name=video_name)
    return schedule


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Time-aware temporal rearrangement for person tubes"
    )
    parser.add_argument("--tubes-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video-name", type=str, required=True)
    parser.add_argument("--compression-ratio", type=float, default=0.30)
    parser.add_argument("--placement-step", type=int, default=5)
    parser.add_argument("--search-radius", type=int, default=200)
    parser.add_argument("--sample-stride", type=int, default=5)
    parser.add_argument("--append-gap", type=int, default=0)
    parser.add_argument("--iou-threshold", type=float, default=0.30)
    parser.add_argument("--hard-pair-collision-limit", type=float, default=0.40)
    parser.add_argument("--hard-frame-iou-limit", type=float, default=0.85)
    parser.add_argument("--lambda-collision", type=float, default=10.0)
    parser.add_argument("--lambda-temporal", type=float, default=2.0)
    parser.add_argument("--lambda-order", type=float, default=2.0)
    parser.add_argument("--lambda-length", type=float, default=1.0)
    parser.add_argument("--lambda-crowding", type=float, default=1.0)
    parser.add_argument("--max-concurrent-tubes", type=int, default=3)
    parser.add_argument("--local-search-iterations", type=int, default=10)
    parser.add_argument("--local-search-radius", type=int, default=30)
    parser.add_argument("--local-search-step", type=int, default=5)
    parser.add_argument("--improvement-epsilon", type=float, default=1e-6)
    args = parser.parse_args()

    run_temporal_rearrangement(
        tube_json_path=args.tubes_json,
        output_schedule_path=args.output,
        video_name=args.video_name,
        compression_ratio=args.compression_ratio,
        placement_step=args.placement_step,
        search_radius=args.search_radius,
        sample_stride=args.sample_stride,
        append_gap=args.append_gap,
        iou_threshold=args.iou_threshold,
        hard_pair_collision_limit=args.hard_pair_collision_limit,
        hard_frame_iou_limit=args.hard_frame_iou_limit,
        lambda_collision=args.lambda_collision,
        lambda_temporal=args.lambda_temporal,
        lambda_order=args.lambda_order,
        lambda_length=args.lambda_length,
        lambda_crowding=args.lambda_crowding,
        max_concurrent_tubes=args.max_concurrent_tubes,
        local_search_iterations=args.local_search_iterations,
        local_search_radius=args.local_search_radius,
        local_search_step=args.local_search_step,
        improvement_epsilon=args.improvement_epsilon,
    )
