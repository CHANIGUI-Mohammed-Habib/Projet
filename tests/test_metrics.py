"""Métrique officielle du challenge : Se, Sp, MAcc = (Se + Sp) / 2."""
import numpy as np
import pytest

from pcg.metrics import challenge_scores


def test_perfect_classifier_scores_one():
    s = challenge_scores(y_true=[1, 1, 0, 0], y_pred=[1, 1, 0, 0])
    assert s == {"se": 1.0, "sp": 1.0, "macc": 1.0}


def test_worked_example_imbalanced():
    # 4 anormaux dont 3 détectés -> Se = 0.75 ; 6 normaux dont 3 reconnus -> Sp = 0.5
    y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 0, 0, 0, 1, 1, 1]
    s = challenge_scores(y_true, y_pred)
    assert s["se"] == pytest.approx(0.75)
    assert s["sp"] == pytest.approx(0.5)
    assert s["macc"] == pytest.approx(0.625)


def test_always_abnormal_gets_half_macc_regardless_of_prevalence():
    # C'est la raison d'être de MAcc : un classifieur trivial n'en profite pas.
    s = challenge_scores(y_true=[1] + [0] * 99, y_pred=[1] * 100)
    assert s["macc"] == pytest.approx(0.5)


from pcg.metrics import aggregate_by_record, best_threshold


def test_record_score_is_mean_of_its_window_scores():
    rec = aggregate_by_record(
        window_probs=[0.2, 0.4, 0.9, 0.1, 0.8],
        record_ids=["a1", "a1", "b7", "b7", "a1"],
    )
    assert rec == pytest.approx({"a1": (0.2 + 0.4 + 0.8) / 3, "b7": 0.5})


def test_best_threshold_separates_perfectly_separable_scores():
    y = [0, 0, 0, 1, 1]
    scores = [0.10, 0.20, 0.35, 0.60, 0.90]
    t = best_threshold(y, scores)
    assert 0.35 < t <= 0.60
    assert challenge_scores(y, np.asarray(scores) >= t)["macc"] == 1.0
