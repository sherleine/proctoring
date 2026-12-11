import numpy as np
import pytest

from scripts.speaker_eval.metrics import (Thresholds, calibrate, decide, eer, outcome_rates, threshold_for_far,
                                          threshold_for_frr)


def test_eer_is_zero_when_scores_separate_perfectly():
    rate, threshold = eer(np.array([0.8, 0.9]), np.array([0.1, 0.2]))
    assert rate == 0.0 and 0.2 < threshold <= 0.8


def test_eer_of_identical_distributions_is_one_half():
    scores = np.linspace(0, 1, 101)
    assert eer(scores, scores)[0] == pytest.approx(0.5, abs=0.02)


def test_eer_on_overlapping_scores():
    genuine = np.array([0.3, 0.6, 0.7, 0.8])
    impostor = np.array([0.1, 0.2, 0.4, 0.65])
    rate, _ = eer(genuine, impostor)
    assert rate == pytest.approx(0.25, abs=1e-9)  # one of four on each side is wrong at the crossing


def test_far_and_frr_thresholds_meet_their_targets():
    rng = np.random.default_rng(0)
    impostor, genuine = rng.normal(0.1, 0.1, 10_000), rng.normal(0.6, 0.1, 10_000)
    t_far = threshold_for_far(impostor, 0.01)
    assert (impostor >= t_far).mean() <= 0.01
    t_frr = threshold_for_frr(genuine, 0.01)
    assert (genuine < t_frr).mean() <= 0.01


def test_decision_mirrors_the_service_rule():
    t = Thresholds(same=0.5, different=0.3)
    assert decide(0.55, 1.0, t) == "match"
    assert decide(0.2, 5.0, t) == "mismatch"
    assert decide(0.2, 2.0, t) == "inconclusive"  # too short to call a different voice
    assert decide(0.4, 5.0, t) == "inconclusive"


def test_calibration_never_leaves_thresholds_crossed():
    genuine, impostor = np.array([0.2, 0.3, 0.4]), np.array([0.25, 0.35, 0.45])  # heavily overlapping
    t = calibrate(genuine, impostor, genuine)
    assert t.different < t.same


def test_outcome_rates_count_far_and_frr():
    t = Thresholds(same=0.5, different=0.3)
    rates = outcome_rates([(0.6, 5), (0.2, 5), (0.4, 5), (0.2, 2)], [(0.55, 5), (0.1, 5)], t)
    assert rates["FRR"] == 0.25 and rates["FAR"] == 0.5
    assert rates["genuine"] == {"match": 0.25, "inconclusive": 0.5, "mismatch": 0.25}
