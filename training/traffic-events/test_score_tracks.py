"""Regression for an ID switch at the same location and a detection miss."""
from score_tracks import score_sequence


def test_conflicting_id_segments_and_identity_score():
    box = (0.1, 0.1, 0.2, 0.2)
    truth = {100: {"A": box}, 200: {"A": box}, 300: {"A": box}}
    prediction = {100: {"p1": box}, 200: {"p2": box}}
    result, mapping = score_sequence(truth, prediction, 0.5)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 0, 1)
    assert result["id_switches"] == 1
    assert result["idf1"] == 2 / 5
    assert [(row["start_pts"], row["end_pts"]) for row in mapping] == [(100, 100), (200, 200)]
