"""Sounding-pair music metrics, including held notes and percussion exclusion.

AI attribution: OpenAI Codex, 2026-11-28. See ATTRIBUTION.md.
"""

import pytest
from symusic import Note, Score, Track

from tunesmith.attributes import MusicAttributes
from tunesmith.eval.metrics import harsh_intervals, music_metrics, summarize


def test_simultaneous_attacks_count_one_chord_once():
    result=harsh_intervals([(0,480,p,80) for p in (60,61,66)])
    assert result["sounding_pairs"] == 3
    assert result["semitone_interval_rate"] == pytest.approx(1/3)
    assert result["tritone_interval_rate"] == pytest.approx(1/3)
    assert result["harsh_interval_rate"] == pytest.approx(2/3)


def test_held_notes_count_and_releases_precede_attacks():
    result=harsh_intervals([(0,480,60,80),(120,120,61,80),(240,120,64,80)])
    assert result["sounding_pairs"] == 2
    assert result["semitone_interval_rate"] == .5
    assert result["tritone_interval_rate"] == 0


def test_monophonic_rate_is_undefined_not_zero():
    assert harsh_intervals([(0,120,60,80),(120,120,61,80)])["harsh_interval_rate"] is None
    assert harsh_intervals([])["sounding_pairs"] == 0


def test_drums_do_not_create_pitched_dissonance():
    score=Score(480)
    pitched=Track(program=0)
    pitched.notes.append(Note(0,480,60,80))
    drums=Track(program=0,is_drum=True)
    drums.notes.append(Note(0,480,61,80))
    score.tracks.extend([pitched,drums])
    result=music_metrics(score,MusicAttributes(),n_bars=1,ensemble=True)
    assert result["sounding_pairs"] == 0
    assert result["in_scale_detected"] == 1


def test_pooled_rate_weights_pairs_and_keeps_piece_means():
    one=harsh_intervals([(0,480,60,80),(0,480,61,80)])
    two=harsh_intervals([(0,480,p,80) for p in (60,64,67)])
    result=summarize([one,two])
    assert result["harsh_interval_rate"] == .5
    assert result["harsh_interval_rate_pooled"] == .25
