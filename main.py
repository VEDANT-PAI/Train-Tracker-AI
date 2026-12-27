"""CLI and launcher entrypoint for Train Tracker AI."""

from __future__ import annotations

import argparse
import json
import os
import sys

from train_tracker_core.config import COCO_TRAIN_CLASS_ID, DEFAULT_TRACKER, load_config
from train_tracker_core.vision_tracker import TrainVideoTracker


def build_parser() -> argparse.ArgumentParser:
    cfg = load_config()
    parser = argparse.ArgumentParser(
        description="Train Tracker AI — Ultralytics YOLO26 railway detection & tracking."
    )
    parser.add_argument(
        "--source",
        default=cfg.default_source,
        help="Path to input video file, stream URL, or camera index (default: test.mp4)",
    )
    parser.add_argument(
        "--model",
        default=cfg.yolo_model,
        help=f"YOLO weights to load (default: {cfg.yolo_model})",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=cfg.yolo_confidence,
        help=f"Confidence threshold between 0.05 and 0.95 (default: {cfg.yolo_confidence})",
    )
    parser.add_argument(
        "--tracker",
        default=DEFAULT_TRACKER,
        help=f"Ultralytics tracker config (default: {DEFAULT_TRACKER})",
    )
    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="Track all COCO object classes instead of filtering to trains (class 6)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save annotated MP4 output video (e.g. outputs/tracked.mp4)",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to export JSON tracking telemetry summary",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Run headless without opening an OpenCV preview window",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the unified Tkinter desktop GUI instead of CLI tracking",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.gui:
        from train_tracker_core.gui import launch_app

        launch_app()
        return 0

    has_display = bool(
        os.environ.get("DISPLAY")
        or os.environ.get("WAYLAND_DISPLAY")
        or sys.platform == "win32"
    )
    show_window = not args.no_show and has_display

    tracker = TrainVideoTracker(
        model_path=args.model,
        confidence=args.conf,
        tracker=args.tracker,
        classes=[] if args.all_classes else [COCO_TRAIN_CLASS_ID],
    )
    summary = tracker.track_video(
        args.source,
        show=show_window,
        output_path=args.output,
        json_out=args.json_out,
        max_frames=args.max_frames,
    )
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
