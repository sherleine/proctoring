from pathlib import Path

import numpy as np
import pytest

from app.core.diarization import DiarizationConfig
from app.core.second_voice import SecondVoiceDetector

SAMPLES = np.zeros(16_000 * 4, dtype=np.float32)


def detector(tmp_path: Path) -> SecondVoiceDetector:
    return SecondVoiceDetector(tmp_path / "seg.onnx", tmp_path / "emb.onnx", DiarizationConfig())


def test_a_missing_model_file_fails_to_load(tmp_path):
    d = detector(tmp_path)
    with pytest.raises(FileNotFoundError):
        d.load()
    assert not d.loaded


def test_not_loaded_means_no_opinion(tmp_path):
    assert detector(tmp_path).diarize(SAMPLES) is None


def test_a_failure_on_a_clip_means_no_opinion(tmp_path):
    class Broken:
        def process(self, samples):
            raise RuntimeError("onnxruntime error")

    d = detector(tmp_path)
    d._sd = Broken()
    assert d.diarize(SAMPLES) is None


def test_raw_turns_go_through_the_service_post_processing(tmp_path):
    class Seg:
        def __init__(self, start, end, speaker):
            self.start, self.end, self.speaker = start, end, speaker

    class Result:
        def sort_by_start_time(self):
            return [Seg(0.0, 2.0, 0), Seg(1.5, 3.0, 1), Seg(3.5, 3.6, 2)]  # S3: 0.1 s, below the minimum speaker time

    class Fake:
        def process(self, samples):
            return Result()

    d = detector(tmp_path)
    d._sd = Fake()
    result = d.diarize(SAMPLES)
    assert result.speaker_count == 2 and result.overlap_seconds == pytest.approx(0.5)
