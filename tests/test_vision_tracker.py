"""Unit tests for TrainVideoTracker with mocked YOLO & OpenCV capture."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from train_tracker_core.config import COCO_TRAIN_CLASS_ID, load_config
from train_tracker_core.vision_tracker import TrainVideoTracker


class _FakeTensor:
    def __init__(self, value: float | list[float]) -> None:
        self._value = value

    def __getitem__(self, idx: int) -> _FakeTensor:
        return self

    def __float__(self) -> float:
        assert isinstance(self._value, (int, float))
        return float(self._value)

    def __int__(self) -> int:
        assert isinstance(self._value, (int, float))
        return int(self._value)

    def tolist(self) -> list[float]:
        assert isinstance(self._value, list)
        return self._value


def _make_fake_box(cls_id: int, conf: float, track_id: int, xyxy: list[float]) -> SimpleNamespace:
    return SimpleNamespace(
        cls=_FakeTensor(cls_id),
        conf=_FakeTensor(conf),
        id=_FakeTensor(track_id),
        xyxy=_FakeTensor(xyxy),
    )


def test_missing_video_raises_file_not_found() -> None:
    tracker = TrainVideoTracker(model_factory=MagicMock())
    with pytest.raises(FileNotFoundError):
        tracker.track_video("does_not_exist.mp4", show=False)


def test_track_video_handles_eof_and_exports_json(tmp_path: Path) -> None:
    dummy_video = tmp_path / "sample.mp4"
    dummy_video.write_bytes(b"placeholder")
    json_out = tmp_path / "summary.json"

    fake_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.get.side_effect = lambda prop: 30.0 if prop == 5 else 2.0 if prop == 7 else 160.0
    fake_cap.read.side_effect = [(True, fake_frame), (True, fake_frame), (False, None)]

    fake_result_1 = SimpleNamespace(
        names={COCO_TRAIN_CLASS_ID: "train"},
        boxes=[_make_fake_box(COCO_TRAIN_CLASS_ID, 0.91, 1, [10.0, 20.0, 100.0, 90.0])],
        plot=lambda: fake_frame.copy(),
    )
    fake_result_2 = SimpleNamespace(
        names={COCO_TRAIN_CLASS_ID: "train"},
        boxes=[_make_fake_box(COCO_TRAIN_CLASS_ID, 0.87, 1, [14.0, 22.0, 105.0, 92.0])],
        plot=lambda: fake_frame.copy(),
    )

    fake_model = MagicMock()
    fake_model.track.side_effect = [[fake_result_1], [fake_result_2]]

    with patch("train_tracker_core.vision_tracker.cv2.VideoCapture", return_value=fake_cap):
        tracker = TrainVideoTracker(
            model_path="yolo26n.pt",
            confidence=0.25,
            model_factory=lambda _p: fake_model,
        )
        summary = tracker.track_video(
            str(dummy_video),
            show=False,
            json_out=json_out,
            sample_stride=1,
        )

    assert summary.processed_frames == 2
    assert summary.total_detections == 2
    assert summary.unique_track_ids == [1]
    assert summary.class_counts == {"train": 2}
    assert summary.max_confidence == pytest.approx(0.91)
    assert json_out.exists()
    saved = json.loads(json_out.read_text(encoding="utf-8"))
    assert saved["unique_track_count"] == 1
    fake_cap.release.assert_called_once()


def test_config_defaults() -> None:
    cfg = load_config(Path("/nonexistent/.env"))
    assert cfg.yolo_model == "yolo26n.pt"
    assert cfg.banner_image_path.name == "rail-banner.jpg"
