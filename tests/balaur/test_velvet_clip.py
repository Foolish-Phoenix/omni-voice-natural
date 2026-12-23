import numpy as np

from balaur import velvet_clip


def test_passages_are_long_enough_for_a_base_clip():
    for text in velvet_clip.PASSAGES.values():
        words = len(text.split())
        assert 40 <= words <= 70          # about 18-22 s at her pace
        assert text.count(".") >= 3       # several sentence endings to copy


def test_summary_line():
    rate = 16000
    t = np.arange(rate * 3) / rate
    audio = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    line = velvet_clip.summary("x-1", "one two three four five six", audio, rate)
    assert line.startswith("x-1: 3.0 s, 120 wpm")


def test_lively_set_moves_more_than_the_calm_one():
    import balaur.velvet_clip as vc

    # a question, a laugh or a gasp in each lively passage; their own words, a good length
    assert set(vc.LIVELY) == {"candles", "market", "dare", "storm"}
    for text in vc.LIVELY.values():
        assert 35 <= len(text.split()) <= 60
    assert "livelier" in vc.LIVELY_VOICE and "never theatrical" in vc.LIVELY_VOICE
    rate = 24000
    t = np.arange(rate * 2) / rate
    flat = 0.5 * np.sin(2 * np.pi * 200 * t)
    gliding = 0.5 * np.sin(2 * np.pi * (150 * t + 50 * t ** 2))  # 150 -> 350 Hz
    assert vc.pitch_range(gliding, rate) > vc.pitch_range(flat, rate) + 3
    assert vc.likeness([1, 0, 1], [1, 0, 1]) > 0.99
    assert vc.likeness([1, 0], [0, 1]) < 0.01
