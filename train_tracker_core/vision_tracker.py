"""YOLO26 / Ultralytics video detection and multi-object tracking pipeline."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

from train_tracker_core.config import (
    COCO_TRAIN_CLASS_ID,
    DEFAULT_MODEL,
    DEFAULT_TRACKER,
)


@dataclass
class FrameDetection:
    """Single tracked object detection on a video frame."""

    frame_index: int
    timestamp_sec: float
    track_id: int | None
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]


@dataclass
class TrackingSummary:
    """Aggregated telemetry from running TrainVideoTracker on a video."""

    source: str
    model: str
    total_frames: int
    processed_frames: int
    fps_video: float
    fps_processing: float
    total_detections: int
    unique_track_ids: list[int] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)
    max_confidence: float = 0.0
    output_video: str | None = None
    sample_detections: list[FrameDetection] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["unique_track_count"] = len(self.unique_track_ids)
        return payload


class TrainVideoTracker:
    """Runs Ultralytics YOLO tracking over video files or camera streams."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        confidence: float = 0.25,
        tracker: str = DEFAULT_TRACKER,
        classes: list[int] | None = None,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.model_path = model_path
        self.confidence = confidence
        self.tracker = tracker
        self.classes = classes if classes is not None else [COCO_TRAIN_CLASS_ID]
        self._model_factory = model_factory or YOLO
        self._model: Any = None

    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = self._model_factory(self.model_path)
        return self._model

    def track_video(
        self,
        source: str | int,
        *,
        show: bool = True,
        output_path: str | Path | None = None,
        json_out: str | Path | None = None,
        max_frames: int | None = None,
        sample_stride: int = 10,
        on_progress: Callable[[int, int, TrackingSummary], None] | None = None,
    ) -> TrackingSummary:
        """Process a video stream, tracking objects and optionally rendering/saving output."""
        is_stream = isinstance(source, str) and source.startswith(
            ("rtsp://", "http://", "https://")
        )
        if isinstance(source, str) and not source.isdigit() and not is_stream:
            src_path = Path(source)
            if not src_path.exists():
                raise FileNotFoundError(f"Video source not found: {source}")

        cap_source = int(source) if isinstance(source, str) and source.isdigit() else source
        cap = cv2.VideoCapture(cap_source)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {source}")

        fps_video = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps_video <= 0:
            fps_video = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        writer = None
        resolved_output: str | None = None
        if output_path is not None and width > 0 and height > 0:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_file), fourcc, fps_video, (width, height))
            resolved_output = str(out_file)

        unique_ids: set[int] = set()
        class_counts: dict[str, int] = {}
        sample_detections: list[FrameDetection] = []
        total_detections = 0
        max_confidence = 0.0
        processed_frames = 0
        display_enabled = show
        t0 = time.perf_counter()

        try:
            while True:
                if max_frames is not None and processed_frames >= max_frames:
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                track_kwargs: dict[str, Any] = {
                    "persist": True,
                    "conf": self.confidence,
                    "tracker": self.tracker,
                    "verbose": False,
                }
                if self.classes:
                    track_kwargs["classes"] = self.classes

                results = self.model.track(frame, **track_kwargs)
                result = results[0]
                names = getattr(result, "names", {}) or {}
                frame_active_ids: list[int] = []

                boxes = getattr(result, "boxes", None)
                if boxes is not None and len(boxes) > 0:
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        cls_name = str(names.get(cls_id, cls_id))
                        conf = float(box.conf[0])
                        tid = int(box.id[0]) if box.id is not None else None
                        xyxy = [round(float(v), 2) for v in box.xyxy[0].tolist()]

                        total_detections += 1
                        max_confidence = max(max_confidence, conf)
                        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
                        if tid is not None:
                            unique_ids.add(tid)
                            frame_active_ids.append(tid)

                        if sample_stride > 0 and processed_frames % sample_stride == 0:
                            sample_detections.append(
                                FrameDetection(
                                    frame_index=processed_frames,
                                    timestamp_sec=round(processed_frames / fps_video, 2),
                                    track_id=tid,
                                    class_id=cls_id,
                                    class_name=cls_name,
                                    confidence=round(conf, 4),
                                    bbox_xyxy=xyxy,
                                )
                            )

                if display_enabled or writer is not None:
                    annotated = result.plot()
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    current_fps = (processed_frames + 1) / elapsed
                    self._draw_hud(
                        annotated,
                        model_name=Path(self.model_path).name,
                        frame_idx=processed_frames,
                        fps=current_fps,
                        active_ids=frame_active_ids,
                        total_unique=len(unique_ids),
                    )
                    if writer is not None:
                        writer.write(annotated)
                    if display_enabled:
                        try:
                            cv2.imshow("Train Tracker AI", annotated)
                            key = cv2.waitKey(1) & 0xFF
                            if key in (ord("q"), ord("c"), 27):
                                break
                        except cv2.error:
                            display_enabled = False

                processed_frames += 1
                if on_progress is not None and processed_frames % 5 == 0:
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    partial = TrackingSummary(
                        source=str(source),
                        model=self.model_path,
                        total_frames=total_frames,
                        processed_frames=processed_frames,
                        fps_video=round(fps_video, 2),
                        fps_processing=round(processed_frames / elapsed, 2),
                        total_detections=total_detections,
                        unique_track_ids=sorted(unique_ids),
                        class_counts=dict(class_counts),
                        max_confidence=round(max_confidence, 4),
                        output_video=resolved_output,
                    )
                    on_progress(processed_frames, total_frames, partial)
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if display_enabled:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass

        total_elapsed = max(1e-6, time.perf_counter() - t0)
        summary = TrackingSummary(
            source=str(source),
            model=self.model_path,
            total_frames=total_frames,
            processed_frames=processed_frames,
            fps_video=round(fps_video, 2),
            fps_processing=round(processed_frames / total_elapsed, 2),
            total_detections=total_detections,
            unique_track_ids=sorted(unique_ids),
            class_counts=class_counts,
            max_confidence=round(max_confidence, 4),
            output_video=resolved_output,
            sample_detections=sample_detections,
        )

        if json_out is not None:
            json_file = Path(json_out)
            json_file.parent.mkdir(parents=True, exist_ok=True)
            json_file.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")

        return summary

    @staticmethod
    def _draw_hud(
        frame: Any,
        *,
        model_name: str,
        frame_idx: int,
        fps: float,
        active_ids: list[int],
        total_unique: int,
    ) -> None:
        """Render a clean, readable telemetry HUD onto the annotated frame."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (310, 92), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.putText(
            frame,
            f"Train Tracker AI | {model_name}",
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (56, 189, 248),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Frame: {frame_idx} | FPS: {fps:.1f}",
            (20, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )
        ids_label = ", ".join(f"#{i}" for i in active_ids[:4]) if active_ids else "none"
        cv2.putText(
            frame,
            f"Tracks: {ids_label} (unique: {total_unique})",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (251, 191, 36),
            1,
            cv2.LINE_AA,
        )
