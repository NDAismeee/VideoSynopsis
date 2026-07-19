import sys
from pathlib import Path

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from background_extraction import (
    build_person_exclusion_mask,
    expand_and_clip_bbox,
    select_sample_frame_ids,
)
from foreground_extraction import (
    extract_foreground_patch,
    get_or_interpolate_bbox,
)
from render_synopsis import (
    alpha_blend_patch,
    build_tasks_by_original_frame,
    sort_patches_for_compositing,
)


def test_select_sample_frame_ids():
    ids = select_sample_frame_ids(1000, 5)
    assert ids == [1, 251, 500, 750, 1000]
    assert all(1 <= frame_id <= 1000 for frame_id in ids)
    assert len(ids) == len(set(ids))


def test_expand_and_clip_bbox():
    x1, y1, x2, y2 = expand_and_clip_bbox([10, 10, 50, 50], 100, 100, 5)
    assert x1 == 5
    assert y1 == 5
    assert x2 == 65
    assert y2 == 65


def test_person_exclusion_mask():
    mask = build_person_exclusion_mask(
        (100, 100, 3),
        [{"x": "10", "y": "10", "w": "20", "h": "20"}],
        bbox_padding=0,
    )
    assert mask[10:30, 10:30].max() == 255
    assert mask[0, 0] == 0


def test_bbox_interpolation():
    lookup = {
        10: {"bbox": [0, 0, 10, 10]},
        20: {"bbox": [10, 10, 10, 10]},
    }
    bbox = get_or_interpolate_bbox(lookup, 15, max_gap=10)
    assert bbox == [5, 5, 10, 10]
    assert get_or_interpolate_bbox(lookup, 50, max_gap=10) is None


def test_foreground_patch_on_difference():
    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    background = np.zeros((50, 50, 3), dtype=np.uint8)
    frame[10:30, 10:30] = (0, 0, 255)
    patch = extract_foreground_patch(
        frame,
        background,
        [10, 10, 20, 20],
        diff_threshold=10,
    )
    assert patch is not None
    assert patch["alpha"].max() > 0.0


def test_build_tasks_by_original_frame():
    tubes_by_id = {
        1: {
            "tube_id": 1,
            "start_frame": 100,
            "frames": [{"frame_id": 100, "bbox": [0, 0, 10, 10]}],
        }
    }
    schedule_items = [
        {
            "tube_id": 1,
            "original_start_frame": 100,
            "synopsis_start_frame": 0,
            "synopsis_end_frame": 2,
            "importance_rank": 1,
        }
    ]
    tasks = build_tasks_by_original_frame(schedule_items, tubes_by_id)
    assert len(tasks[100]) == 1
    assert tasks[101][0]["synopsis_frame"] == 1


def test_alpha_blend_patch():
    canvas = np.zeros((20, 20, 3), dtype=np.uint8)
    crop = np.full((10, 10, 3), 255, dtype=np.uint8)
    alpha = np.ones((10, 10), dtype=np.float32)
    alpha_blend_patch(canvas, crop, alpha, (5, 5, 15, 15))
    assert canvas[7, 7, 0] == 255
