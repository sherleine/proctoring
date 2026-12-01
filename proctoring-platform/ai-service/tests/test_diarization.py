"""The pyannote-derived VAD signal (DiarizationResult.speech_segments): fake segmentation output in, the union of
every local speaker's activity out - with the same gap closing / short-piece dropping as the speaker turns.
_interpret() is pure (no model): it only reads the segmentation scores and the window layout."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.diarization import DiarizationConfig, DiarizationModel

DURATION = 10.0
FRAMES = 1000  # 10 ms frames over one 10 s window
LOCAL = 3


def interpret(active: dict[int, list[tuple[float, float]]], **config):
    """active: local speaker -> spans (seconds) where its segmentation score is above the activation threshold."""
    data = np.zeros((1, FRAMES, LOCAL), dtype=np.float32)
    for k, spans in active.items():
        for s, e in spans:
            data[0, int(round(s * 100)):int(round(e * 100)), k] = 1.0
    windows = [SimpleNamespace(start=0.0, duration=DURATION)]
    service = DiarizationModel(DiarizationConfig(**config))
    return service._interpret(data, windows, DURATION, np.zeros(int(DURATION * 16_000), dtype=np.float32))


def spans(result):
    return [(pytest.approx(s, abs=0.02), pytest.approx(e, abs=0.02)) for s, e in result.speech_segments]


def test_silence_has_no_speech():
    result = interpret({})
    assert result.speech_segments == [] and result.speech_seconds == 0.0


def test_speech_is_the_union_of_all_local_speakers():
    result = interpret({0: [(1.0, 3.0)], 1: [(2.5, 4.0)]})
    assert spans(result) == [(1.0, 4.0)]
    assert result.speech_seconds == pytest.approx(3.0, abs=0.03)


def test_short_gaps_are_closed_and_short_pieces_dropped():
    # gap 0.3 s < merge_gap 0.5 s -> closed; a 0.2 s blip < min_turn 0.3 s -> dropped; 0.6 s piece -> kept
    result = interpret({0: [(1.0, 2.0), (2.3, 3.0), (6.0, 6.2)], 1: [(8.0, 8.6)]})
    assert spans(result) == [(1.0, 3.0), (8.0, 8.6)]


def test_a_short_utterance_counts_as_speech_even_though_it_is_too_short_to_be_a_speaker():
    # 0.6 s is below min_speaker_seconds (1.0 s): no diarized speaker, but it IS speech for VAD purposes
    result = interpret({2: [(5.0, 5.6)]})
    assert result.speakers == []
    assert spans(result) == [(5.0, 5.6)]


def test_existing_speaker_outputs_are_unchanged_by_the_new_signal():
    result = interpret({0: [(1.0, 3.0)], 1: [(5.0, 7.0)]})
    assert [s.label for s in result.speakers] == ["S1", "S2"]
    assert [(round(s, 1), round(e, 1), who) for s, e, who in result.turns] == [(1.0, 3.0, "S1"), (5.0, 7.0, "S2")]
    assert result.overlaps == []
    assert spans(result) == [(1.0, 3.0), (5.0, 7.0)]


# ------------------------------------------------------------------ full pyannote pipeline (DIARIZATION_MODE=full)
# _from_turns() turns the full pipeline's speaker turns into the same DiarizationResult as the legacy path. It is pure:
# pyannote labels -> second spans in, anonymous speakers / overlaps / exclusive speech out.

def from_turns(turns: dict[str, list[tuple[float, float]]], **config):
    service = DiarizationModel(DiarizationConfig(**config))
    return service._from_turns(turns, DURATION, np.zeros(int(DURATION * 16_000), dtype=np.float32))


def test_full_mode_one_speaker_in_several_turns_stays_one_speaker():
    # one pyannote label across the whole clip (the clustering already joined it): pauses are not new speakers
    result = from_turns({"SPEAKER_00": [(0.5, 2.0), (3.0, 4.5), (6.0, 8.0)]})
    assert [s.label for s in result.speakers] == ["S1"] and result.overlaps == []
    assert result.speakers[0].exclusive_seconds == pytest.approx(5.0, abs=0.03)


def test_full_mode_short_pause_inside_a_turn_is_closed():
    result = from_turns({"SPEAKER_00": [(1.0, 2.0), (2.3, 3.0)]})
    assert [(round(s, 1), round(e, 1)) for s, e, _ in result.turns] == [(1.0, 3.0)]


def test_full_mode_a_second_label_heard_only_briefly_is_not_a_speaker():
    # 0.4 s second label during the main speech (an overlap blip): below min_speaker_seconds -> dropped, and the
    # main speaker's speech is kept whole (no overlap is left to exclude)
    result = from_turns({"SPEAKER_00": [(0.5, 6.0)], "SPEAKER_01": [(3.0, 3.4)]})
    assert [s.label for s in result.speakers] == ["S1"] and result.overlaps == []
    assert result.speakers[0].exclusive_seconds == pytest.approx(5.5, abs=0.03)


def test_full_mode_two_speakers_with_overlap():
    result = from_turns({"SPEAKER_01": [(4.0, 7.0)], "SPEAKER_00": [(0.5, 5.0)]})
    assert [s.label for s in result.speakers] == ["S1", "S2"]  # by first appearance, not pyannote's label
    assert [(round(s, 1), round(e, 1)) for s, e in result.overlaps] == [(4.0, 5.0)]
    s1, s2 = result.speakers
    assert s1.exclusive_seconds == pytest.approx(3.5, abs=0.03) and s2.exclusive_seconds == pytest.approx(2.0, abs=0.03)


def test_full_mode_overlap_shorter_than_the_minimum_is_not_reported_but_still_excluded():
    result = from_turns({"SPEAKER_00": [(0.5, 4.3)], "SPEAKER_01": [(4.0, 7.0)]})  # 0.3 s overlap < 0.5 s
    assert result.overlaps == []
    assert result.speakers[0].exclusive_seconds == pytest.approx(3.5, abs=0.03)  # the shared 0.3 s is not "clean"


def test_full_mode_silence():
    result = from_turns({})
    assert result.speakers == [] and result.turns == [] and result.speech_segments == []


def test_diarization_mode_is_validated():
    with pytest.raises(ValueError):
        DiarizationModel(DiarizationConfig(mode="other"))
    assert DiarizationModel(DiarizationConfig()).model_id.endswith(":full")
    assert DiarizationModel(DiarizationConfig(mode="segmentation")).model_id.endswith(":segmentation")
