import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from temporal_rearrangement import (
    build_scheduler_config,
    compute_candidate_order_cost,
    compute_incremental_length_cost,
    compute_soft_collision_for_candidate,
    compute_temporal_cost,
    generate_candidate_starts,
    schedule_tubes_time_aware_local_search,
    soft_frame_collision,
)


def test_soft_frame_collision():
    assert soft_frame_collision(0.2, 0.3) == 0.0
    assert soft_frame_collision(0.3, 0.3) == 0.0
    assert soft_frame_collision(1.0, 0.3) == 1.0
    assert abs(soft_frame_collision(0.5, 0.3) - 0.285714) < 1e-5


def test_temporal_cost():
    assert compute_temporal_cost(90, 90, 300) == 0.0
    assert compute_temporal_cost(105, 90, 300) == 0.05


def test_candidate_generation():
    scheduled = [
        {"synopsis_start_frame": 0, "synopsis_end_frame": 19},
        {"synopsis_start_frame": 25, "synopsis_end_frame": 44},
    ]
    candidates = generate_candidate_starts(
        desired_start=90,
        scheduled_items=scheduled,
        search_radius=20,
        placement_step=5,
        append_gap=0,
    )
    assert all(c >= 0 for c in candidates)
    assert 90 in candidates
    assert 0 in candidates
    assert 45 in candidates
    assert len(candidates) == len(set(candidates))
    assert candidates[0] == 90


def test_order_violation():
    tube_d = {"tube_id": 1, "start_frame": 250, "duration": 20}
    tube_b = {"tube_id": 2, "start_frame": 400, "duration": 20}
    tubes_by_id = {1: tube_d, 2: tube_b}
    scheduled = [
        {"tube_id": 2, "synopsis_start_frame": 105},
    ]
    ok = compute_candidate_order_cost(tube_d, 95, scheduled, tubes_by_id, 300)
    bad = compute_candidate_order_cost(tube_d, 130, scheduled, tubes_by_id, 300)
    assert ok == 0.0
    assert bad > 0.0


def test_length_cost():
    scheduled = [{"synopsis_end_frame": 119}]
    c50 = compute_incremental_length_cost(50, 100, scheduled, 300)
    c120 = compute_incremental_length_cost(120, 100, scheduled, 300)
    assert abs(c50 - 30 / 300) < 1e-9
    assert abs(c120 - 100 / 300) < 1e-9


def test_soft_collision_aggregation():
    tube_a = {
        "tube_id": 1,
        "start_frame": 0,
        "end_frame": 9,
        "duration": 10,
        "frames": [
            {"frame_id": i, "bbox": [10, 10, 50, 50]} for i in range(10)
        ],
    }
    tube_b = {
        "tube_id": 2,
        "start_frame": 0,
        "end_frame": 9,
        "duration": 10,
        "frames": [
            {"frame_id": i, "bbox": [20, 20, 50, 50]} for i in range(10)
        ],
    }
    from temporal_rearrangement import build_frame_lookup

    lookups = {
        1: build_frame_lookup(tube_a),
        2: build_frame_lookup(tube_b),
    }
    scheduled = [
        {
            "tube_id": 1,
            "synopsis_start_frame": 0,
            "synopsis_end_frame": 9,
        }
    ]
    result = compute_soft_collision_for_candidate(
        candidate_tube=tube_b,
        candidate_start=0,
        scheduled_items=scheduled,
        tubes_by_id={1: tube_a, 2: tube_b},
        lookups_by_id=lookups,
        iou_threshold=0.3,
        sample_stride=1,
    )
    assert result["num_valid_comparisons"] == 10
    assert result["collision_cost"] > 0.0


def _make_synthetic_tubes():
    def frames(start, bbox):
        return [
            {"frame_id": start + i, "bbox": bbox}
            for i in range(20)
        ]

    return [
        {
            "tube_id": 1,
            "start_frame": 0,
            "end_frame": 19,
            "duration": 20,
            "num_observed_frames": 20,
            "importance_score": 0.9,
            "importance_rank": 1,
            "frames": frames(0, [10, 10, 40, 80]),
        },
        {
            "tube_id": 2,
            "start_frame": 30,
            "end_frame": 49,
            "duration": 20,
            "num_observed_frames": 20,
            "importance_score": 0.7,
            "importance_rank": 2,
            "frames": frames(30, [200, 10, 40, 80]),
        },
        {
            "tube_id": 3,
            "start_frame": 60,
            "end_frame": 79,
            "duration": 20,
            "num_observed_frames": 20,
            "importance_score": 0.5,
            "importance_rank": 3,
            "frames": frames(60, [12, 12, 40, 80]),
        },
    ]


def test_integration_synthetic():
    config = build_scheduler_config(
        compression_ratio=0.5,
        search_radius=30,
        placement_step=5,
        local_search_iterations=3,
        local_search_radius=15,
    )
    tubes = _make_synthetic_tubes()
    result = schedule_tubes_time_aware_local_search(tubes, config)

    assert result["algorithm"] == "time_aware_weighted_greedy_local_search"
    assert (
        result["final_global_cost"]["total_cost"]
        <= result["initial_global_cost"]["total_cost"] + 1e-9
    )

    for item in result["schedule"]:
        assert item["synopsis_start_frame"] >= 0
        assert item["synopsis_end_frame"] == (
            item["synopsis_start_frame"] + item["duration"] - 1
        )
        assert "desired_start_frame" in item
        assert "placement_cost_breakdown" in item


def test_determinism():
    config = build_scheduler_config(
        compression_ratio=0.5,
        search_radius=20,
        local_search_iterations=2,
    )
    tubes = _make_synthetic_tubes()
    r1 = schedule_tubes_time_aware_local_search(tubes, config)
    r2 = schedule_tubes_time_aware_local_search(tubes, config)
    starts1 = [i["synopsis_start_frame"] for i in r1["schedule"]]
    starts2 = [i["synopsis_start_frame"] for i in r2["schedule"]]
    assert starts1 == starts2
