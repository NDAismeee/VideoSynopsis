import argparse
import csv
import json
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from background_extraction import extract_clean_background
from detect_person_yolov12 import YOLO12M_MODEL, run_person_detection
from generate_tubes import (
    generate_tubes_from_tracks,
    rank_tubes,
    save_tubes_json,
    save_tubes_txt,
)
from io_utils import save_pipeline_log, setup_logging
from render_synopsis import render_synopsis_video
from temporal_rearrangement import run_temporal_rearrangement
from track_person_deepsort import run_person_tracking
from visualize_tracks import run_track_visualization

logger = setup_logging("run_pipeline")


def run_person_tube_pipeline(
    video_path: Path,
    output_dir: Path,
    conf_threshold: float = 0.25,
    model_path: str = YOLO12M_MODEL,
    min_tube_duration: int = 30,
    min_observed_frames: int = 15,
    min_avg_bbox_area: float = 800,
    skip_tracking: bool = False,
    skip_visualization: bool = False,
    skip_detection: bool = False,
    max_age: int = 30,
    n_init: int = 3,
    rank_tubes_enabled: bool = True,
    run_rearrangement: bool = True,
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
    skip_tube_generation: bool = False,
    skip_synopsis_render: bool = False,
    background_sample_count: int = 120,
    background_bbox_padding: int = 15,
    background_inpaint_radius: int = 3,
    foreground_bbox_padding: int = 4,
    foreground_diff_threshold: int = 25,
    foreground_morph_kernel_size: int = 5,
    foreground_feather_sigma: float = 2.0,
    bbox_interpolation_max_gap: int = 10,
    synopsis_codec: str = "mp4v",
) -> dict:
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    video_name = video_path.stem

    detection_csv = output_dir / "detections" / f"{video_name}_yolov12_person_detections.csv"
    track_csv = output_dir / "tracks" / f"{video_name}_deepsort_person_tracks.csv"
    tube_txt = output_dir / "tubes" / f"{video_name}_person_tubes.txt"
    tube_json = output_dir / "tubes" / f"{video_name}_person_tubes.json"
    schedule_json = output_dir / "synopsis" / f"{video_name}_tube_schedule.json"
    background_image = output_dir / "backgrounds" / f"{video_name}_background.png"
    synopsis_video = output_dir / "synopsis" / f"{video_name}_synopsis.mp4"
    render_summary_json = (
        output_dir / "synopsis" / f"{video_name}_render_summary.json"
    )
    log_json = output_dir / "logs" / f"{video_name}_pipeline_log.json"
    vis_video = output_dir / "visualizations" / f"{video_name}_deepsort_person_tracks_vis.mp4"
    vis_summary = output_dir / "visualizations" / f"{video_name}_person_count.json"

    for sub in (
        "detections",
        "tracks",
        "tubes",
        "synopsis",
        "backgrounds",
        "logs",
        "visualizations",
    ):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    t0 = time.perf_counter()
    stats: dict = {
        "video_name": video_name,
        "video_path": str(video_path),
        "model": model_path,
        "tracker": "deepsort",
        "conf_threshold": conf_threshold,
        "deepsort": {
            "max_age": max_age,
            "n_init": n_init,
        },
        "filter": {
            "min_tube_duration": min_tube_duration,
            "min_observed_frames": min_observed_frames,
            "min_avg_bbox_area": min_avg_bbox_area,
        },
        "temporal_rearrangement": {
            "enabled": run_rearrangement,
            "algorithm": "time_aware_weighted_greedy_local_search",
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
        },
        "synopsis_rendering": {
            "enabled": not skip_synopsis_render,
            "background_sample_count": background_sample_count,
            "background_bbox_padding": background_bbox_padding,
            "background_inpaint_radius": background_inpaint_radius,
            "foreground_bbox_padding": foreground_bbox_padding,
            "foreground_diff_threshold": foreground_diff_threshold,
            "foreground_morph_kernel_size": foreground_morph_kernel_size,
            "foreground_feather_sigma": foreground_feather_sigma,
            "bbox_interpolation_max_gap": bbox_interpolation_max_gap,
            "synopsis_codec": synopsis_codec,
        },
    }

    if not skip_synopsis_render and not run_rearrangement:
        if skip_tube_generation and not schedule_json.is_file():
            raise ValueError(
                "Synopsis rendering requires an existing tube schedule JSON."
            )
        if not skip_tube_generation:
            raise ValueError(
                "Synopsis rendering requires temporal rearrangement."
            )

    if not skip_tracking:
        if not skip_detection:
            logger.info("Stage 1a: YOLOv12 person detection")
            detections = run_person_detection(
                video_path=video_path,
                output_csv=detection_csv,
                conf_threshold=conf_threshold,
                model_path=model_path,
            )
            stats["num_detections"] = len(detections)
        else:
            logger.info("Skipping detection (using existing %s)", detection_csv)
            if not detection_csv.is_file():
                raise FileNotFoundError(f"Missing detection CSV: {detection_csv}")
            with detection_csv.open("r", newline="") as f:
                stats["num_detections"] = sum(1 for _ in csv.DictReader(f))

        logger.info("Stage 1b: DeepSORT person tracking")
        tracks = run_person_tracking(
            video_path=video_path,
            detection_csv=detection_csv,
            output_csv=track_csv,
            max_age=max_age,
            n_init=n_init,
        )
        stats["num_track_rows"] = len(tracks)
    else:
        logger.info("Skipping detection and tracking (using existing %s)", track_csv)
        if not track_csv.is_file():
            raise FileNotFoundError(f"Missing track CSV: {track_csv}")

    if skip_tube_generation:
        if not tube_json.is_file():
            raise FileNotFoundError(f"Missing tube JSON: {tube_json}")
        logger.info("Skipping tube generation (using existing %s)", tube_json)
        with tube_json.open("r") as f:
            tube_data = json.load(f)
        tubes = tube_data.get("tubes", [])
        stats["num_tubes"] = len(tubes)
        valid_tube_ids = {t["tube_id"] for t in tubes}
    else:
        logger.info("Stage 2: Tube generation")
        tubes = generate_tubes_from_tracks(
            track_csv=track_csv,
            min_tube_duration=min_tube_duration,
            min_observed_frames=min_observed_frames,
            min_avg_bbox_area=min_avg_bbox_area,
        )

        if rank_tubes_enabled:
            tubes = rank_tubes(tubes)

        save_tubes_txt(tubes, tube_txt)
        save_tubes_json(tubes, tube_json, video_name=video_name)

        stats["num_tubes"] = len(tubes)
        valid_tube_ids = {t["tube_id"] for t in tubes}

    if run_rearrangement:
        logger.info("Stage 3: Temporal rearrangement")
        schedule = run_temporal_rearrangement(
            tube_json_path=tube_json,
            output_schedule_path=schedule_json,
            video_name=video_name,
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
        stats["num_scheduled_tubes"] = schedule["num_scheduled_tubes"]
        stats["synopsis_num_frames"] = schedule["synopsis_num_frames"]
        stats["actual_compression_ratio"] = schedule.get(
            "actual_compression_ratio"
        )
        stats["initial_global_cost"] = schedule.get("initial_global_cost")
        stats["final_global_cost"] = schedule.get("final_global_cost")
    else:
        logger.info("Skipping temporal rearrangement")
        if not skip_synopsis_render and not schedule_json.is_file():
            raise FileNotFoundError(f"Missing schedule JSON: {schedule_json}")

    if not skip_synopsis_render:
        logger.info("Stage 4: Clean background extraction")
        background_stats = extract_clean_background(
            video_path=video_path,
            track_csv=track_csv,
            output_path=background_image,
            sample_count=background_sample_count,
            bbox_padding=background_bbox_padding,
            inpaint_radius=background_inpaint_radius,
        )
        stats["background_extraction"] = background_stats

        logger.info("Stage 5: Synopsis video rendering")
        render_stats = render_synopsis_video(
            video_path=video_path,
            tube_json_path=tube_json,
            schedule_json_path=schedule_json,
            background_path=background_image,
            output_video_path=synopsis_video,
            summary_json_path=render_summary_json,
            foreground_bbox_padding=foreground_bbox_padding,
            diff_threshold=foreground_diff_threshold,
            morph_kernel_size=foreground_morph_kernel_size,
            feather_sigma=foreground_feather_sigma,
            bbox_interpolation_max_gap=bbox_interpolation_max_gap,
            codec=synopsis_codec,
        )
        stats["synopsis_render_results"] = render_stats
    else:
        logger.info("Skipping synopsis background extraction and rendering")

    if not skip_visualization:
        logger.info("Stage 6: Track visualization video")
        vis_stats = run_track_visualization(
            video_path=video_path,
            track_csv=track_csv,
            output_video=vis_video,
            summary_json=vis_summary,
            valid_tube_ids=valid_tube_ids,
        )
        stats["total_unique_persons"] = vis_stats["total_unique_persons"]
        stats["total_valid_persons"] = vis_stats.get("total_valid_persons", len(tubes))
    else:
        logger.info("Skipping visualization")

    stats["outputs"] = {
        "detections": str(detection_csv),
        "tracks": str(track_csv),
        "tubes_txt": str(tube_txt),
        "tubes_json": str(tube_json),
        "tube_schedule": str(schedule_json),
        "background_image": str(background_image),
        "synopsis_video": str(synopsis_video),
        "synopsis_render_summary": str(render_summary_json),
        "visualization_video": str(vis_video),
        "person_count_summary": str(vis_summary),
    }
    stats["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    save_pipeline_log(log_json, stats)

    logger.info(
        "Pipeline done: %d tubes -> %s (%.1fs)",
        len(tubes),
        tube_txt,
        stats["elapsed_seconds"],
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Person tube extraction: YOLOv12m + DeepSORT + temporal rearrangement"
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("videos/Vid1.mp4"),
        help="Input surveillance video",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Output root directory",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--model", type=str, default=YOLO12M_MODEL)
    parser.add_argument("--max-age", type=int, default=30, help="DeepSORT max_age")
    parser.add_argument("--n-init", type=int, default=3, help="DeepSORT n_init")
    parser.add_argument("--min-tube-duration", type=int, default=30)
    parser.add_argument("--min-observed-frames", type=int, default=15)
    parser.add_argument("--min-avg-bbox-area", type=float, default=800)
    parser.add_argument("--skip-tracking", action="store_true")
    parser.add_argument("--skip-visualization", action="store_true")
    parser.add_argument("--skip-detection", action="store_true")
    parser.add_argument("--no-rank-tubes", action="store_true")
    parser.add_argument("--no-rearrangement", action="store_true")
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
    parser.add_argument("--skip-tube-generation", action="store_true")
    parser.add_argument("--skip-synopsis-render", action="store_true")
    parser.add_argument("--background-sample-count", type=int, default=120)
    parser.add_argument("--background-bbox-padding", type=int, default=15)
    parser.add_argument("--background-inpaint-radius", type=int, default=3)
    parser.add_argument("--foreground-bbox-padding", type=int, default=4)
    parser.add_argument("--foreground-diff-threshold", type=int, default=25)
    parser.add_argument("--foreground-morph-kernel-size", type=int, default=5)
    parser.add_argument("--foreground-feather-sigma", type=float, default=2.0)
    parser.add_argument("--bbox-interpolation-max-gap", type=int, default=10)
    parser.add_argument("--synopsis-codec", type=str, default="mp4v")
    args = parser.parse_args()

    try:
        run_person_tube_pipeline(
            video_path=args.video,
            output_dir=args.output_dir,
            conf_threshold=args.conf,
            model_path=args.model,
            min_tube_duration=args.min_tube_duration,
            min_observed_frames=args.min_observed_frames,
            min_avg_bbox_area=args.min_avg_bbox_area,
            skip_tracking=args.skip_tracking,
            skip_visualization=args.skip_visualization,
            skip_detection=args.skip_detection,
            max_age=args.max_age,
            n_init=args.n_init,
            rank_tubes_enabled=not args.no_rank_tubes,
            run_rearrangement=not args.no_rearrangement,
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
            skip_tube_generation=args.skip_tube_generation,
            skip_synopsis_render=args.skip_synopsis_render,
            background_sample_count=args.background_sample_count,
            background_bbox_padding=args.background_bbox_padding,
            background_inpaint_radius=args.background_inpaint_radius,
            foreground_bbox_padding=args.foreground_bbox_padding,
            foreground_diff_threshold=args.foreground_diff_threshold,
            foreground_morph_kernel_size=args.foreground_morph_kernel_size,
            foreground_feather_sigma=args.foreground_feather_sigma,
            bbox_interpolation_max_gap=args.bbox_interpolation_max_gap,
            synopsis_codec=args.synopsis_codec,
        )
    except Exception as exc:
        logger.error("Pipeline failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
