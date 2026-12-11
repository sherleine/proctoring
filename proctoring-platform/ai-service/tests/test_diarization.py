import numpy as np
import pytest

from app.core.diarization import DiarizationConfig, DiarizationModel

DURATION = 10.0


def from_turns(turns: dict[str, list[tuple[float, float]]], **config):
    """_from_turns() is pure: pyannote's speaker turns in, anonymous speakers / overlaps / exclusive speech out."""
    service = DiarizationModel(DiarizationConfig(**config))
    return service._from_turns(turns, DURATION, np.zeros(int(DURATION * 16_000), dtype=np.float32))


def spans(result):
    return [(pytest.approx(s, abs=0.02), pytest.approx(e, abs=0.02)) for s, e in result.speech_segments]


def test_silence_has_no_speech():
    result = from_turns({})
    assert result.speech_segments == [] and result.speech_seconds == 0.0


def test_speech_is_the_union_of_all_speakers():
    result = from_turns({"SPEAKER_00": [(1.0, 3.0)], "SPEAKER_01": [(2.5, 4.0)]})
    assert spans(result) == [(1.0, 4.0)]
    assert result.speech_seconds == pytest.approx(3.0, abs=0.03)


def test_short_gaps_are_closed_and_short_pieces_dropped():
    # gap 0.2 s < merge_gap 0.25 s -> closed; a 0.1 s blip < min_turn 0.15 s -> dropped
    result = from_turns({"SPEAKER_00": [(1.0, 2.0), (2.2, 3.0), (6.0, 6.1)], "SPEAKER_01": [(8.0, 8.6)]})
    assert spans(result) == [(1.0, 3.0), (8.0, 8.6)]


def test_a_very_short_utterance_is_not_a_speaker_but_remains_in_speech_timeline():
    # 0.2 s is below min_speaker_seconds (0.35 s), but above min_turn_seconds (0.15 s)
    result = from_turns({"SPEAKER_02": [(5.0, 5.2)]})
    assert result.speakers == []
    assert spans(result) == [(5.0, 5.2)]


def test_separate_speakers_without_overlap():
    result = from_turns({"SPEAKER_00": [(1.0, 3.0)], "SPEAKER_01": [(5.0, 7.0)]})
    assert [s.label for s in result.speakers] == ["S1", "S2"]
    assert [(round(s, 1), round(e, 1), who) for s, e, who in result.turns] == [(1.0, 3.0, "S1"), (5.0, 7.0, "S2")]
    assert result.overlaps == []
    assert spans(result) == [(1.0, 3.0), (5.0, 7.0)]


def test_one_speaker_in_several_turns_stays_one_speaker():
    # one pyannote label across the whole clip (the clustering already joined it): pauses are not new speakers
    result = from_turns({"SPEAKER_00": [(0.5, 2.0), (3.0, 4.5), (6.0, 8.0)]})
    assert [s.label for s in result.speakers] == ["S1"] and result.overlaps == []
    assert result.speakers[0].exclusive_seconds == pytest.approx(5.0, abs=0.03)


def test_short_pause_inside_a_turn_is_closed():
    result = from_turns({"SPEAKER_00": [(1.0, 2.0), (2.2, 3.0)]})
    assert [(round(s, 1), round(e, 1)) for s, e, _ in result.turns] == [(1.0, 3.0)]


def test_brief_second_speaker_and_overlap_are_retained():
    # Default config: a 0.4 s second speaker inside the first one's speech still counts (it may be a whisper).
    result = from_turns({"SPEAKER_00": [(0.5, 6.0)], "SPEAKER_01": [(3.0, 3.4)]})
    assert [s.label for s in result.speakers] == ["S1", "S2"]
    assert [(round(s, 1), round(e, 1)) for s, e in result.overlaps] == [(3.0, 3.4)]


def test_brief_second_speaker_with_speech_of_its_own_and_overlap_are_retained():
    # 0.4 s alone clears min_exclusive_seconds (0.35 s); the 0.3 s shared with S1 clears the 0.2 s overlap minimum.
    result = from_turns({"SPEAKER_00": [(0.5, 6.0)], "SPEAKER_01": [(5.7, 6.4)]}, min_exclusive_seconds=0.35)
    assert [s.label for s in result.speakers] == ["S1", "S2"]
    assert [(round(s, 1), round(e, 1)) for s, e in result.overlaps] == [(5.7, 6.0)]


@pytest.mark.parametrize("phantom", [[(3.0, 3.4)], [(2.0, 3.1)], [(1.0, 1.5), (4.0, 5.0)], [(5.8, 6.1)]])
def test_a_second_speaker_that_never_speaks_alone_is_a_phantom(phantom):
    # Live recordings of one person alone: segmentation-3.0 reported 0.6-1.75 s of a second speaker lying entirely
    # inside the first one's speech, and the clip (or enrollment) was rejected as more than one voice.
    result = from_turns({"SPEAKER_00": [(0.5, 6.0)], "SPEAKER_01": phantom}, min_exclusive_seconds=0.35)
    assert [s.label for s in result.speakers] == ["S1"] and result.overlaps == []
    assert result.speakers[0].exclusive_seconds == pytest.approx(5.5, abs=0.03)  # its speech is S1's again


def test_the_weakest_phantom_goes_first_and_the_last_speaker_always_stays():
    result = from_turns({"SPEAKER_00": [(0.5, 6.0)], "SPEAKER_01": [(2.0, 3.0)], "SPEAKER_02": [(6.0, 8.0)]},
                        min_exclusive_seconds=0.35)
    assert len(result.speakers) == 2 and result.speakers[1].exclusive_seconds == pytest.approx(2.0, abs=0.03)
    only_overlap = from_turns({"SPEAKER_00": [(1.0, 3.0)], "SPEAKER_01": [(1.0, 3.0)]}, min_exclusive_seconds=0.35)
    assert len(only_overlap.speakers) == 1


def test_two_speakers_with_overlap():
    result = from_turns({"SPEAKER_01": [(4.0, 7.0)], "SPEAKER_00": [(0.5, 5.0)]})
    assert [s.label for s in result.speakers] == ["S1", "S2"]  # by first appearance, not pyannote's label
    assert [(round(s, 1), round(e, 1)) for s, e in result.overlaps] == [(4.0, 5.0)]
    s1, s2 = result.speakers
    assert s1.exclusive_seconds == pytest.approx(3.5, abs=0.03) and s2.exclusive_seconds == pytest.approx(2.0, abs=0.03)


def test_overlap_at_new_minimum_is_reported():
    result = from_turns({"SPEAKER_00": [(0.5, 4.3)], "SPEAKER_01": [(4.0, 7.0)]})  # 0.3 s overlap >= 0.2 s
    assert [(round(s, 1), round(e, 1)) for s, e in result.overlaps] == [(4.0, 4.3)]
    assert result.speakers[0].exclusive_seconds == pytest.approx(3.5, abs=0.03)  # shared speech is not "clean"


def test_default_diarization_config_uses_less_aggressive_thresholds():
    config = DiarizationConfig()
    assert config.model == "data/diarization-3.1.yaml"
    assert config.min_speaker_seconds == 0.35
    assert config.min_turn_seconds == 0.15
    assert config.merge_gap_seconds == 0.25
    assert config.min_overlap_seconds == 0.2
    assert config.min_exclusive_seconds == 0.0  # phantom removal is off unless a caller (enrollment) asks for it


def test_model_id_names_the_pipeline_and_revision():
    assert DiarizationModel(DiarizationConfig()).model_id == "diarization-3.1@config"
    hub = DiarizationConfig(model="pyannote/speaker-diarization-community-1", revision="3533c8cf8e36")
    assert DiarizationModel(hub).model_id == "speaker-diarization-community-1@3533c8cf"


def test_default_pipeline_file_ships_with_the_service():
    from pathlib import Path

    assert (Path(__file__).resolve().parents[1] / DiarizationConfig().model).is_file()


# ------------------------------------------------------------------ GPU / CPU (AI_DEVICE)

def test_device_choice_never_stops_the_service(monkeypatch):
    import torch
    from app.core.device import resolve_device

    assert resolve_device("cpu") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu" and resolve_device("cuda") == "cpu"  # no GPU: the CPU, with a warning
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "cuda" and resolve_device("cuda") == "cuda"
    with pytest.raises(ValueError):
        resolve_device("gpu")


class FakePipeline:
    """Runs out of GPU memory on its first call while on the GPU."""

    def __init__(self):
        self.moves, self.calls = [], 0

    def to(self, device):
        self.moves.append(device.type)
        return self

    def __call__(self, file):
        import torch

        self.calls += 1
        if self.calls == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "diarized"


def test_a_clip_too_long_for_the_gpu_is_diarized_on_the_cpu_and_the_model_goes_back():
    model = DiarizationModel(DiarizationConfig())
    model._pipeline, model.device = FakePipeline(), "cuda"
    assert model.run(np.zeros(16_000 * 5, dtype=np.float32)) == "diarized"
    assert model._pipeline.moves == ["cpu", "cuda"]


def test_out_of_memory_on_the_cpu_is_an_ordinary_retryable_failure():
    from app.core.errors import TransientEventError

    model = DiarizationModel(DiarizationConfig())
    model._pipeline, model.device = FakePipeline(), "cpu"
    with pytest.raises(TransientEventError):
        model.run(np.zeros(16_000, dtype=np.float32))
