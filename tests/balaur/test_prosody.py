"""Word-timing measures for relaxed narration (Balaur fork)."""

from balaur.prosody import Word, pace_wpm, phrase_gap, sentence_ends, small_word_share, syllables


def test_small_words_light():
    words = [Word("the", 0.0, 0.1), Word("garden", 0.1, 0.6), Word("of", 0.6, 0.68), Word("roses", 0.7, 1.2)]
    assert small_word_share(words) < 0.5


def test_share_none_without_small_words():
    words = [Word("garden", 0.0, 0.5), Word("roses", 0.6, 1.1)]
    assert small_word_share(words) is None


def test_phrase_gap_skips_sentence_end():
    words = [Word("one", 0.0, 0.3), Word("end.", 0.35, 0.6), Word("three", 1.4, 1.7), Word("four", 1.77, 2.0)]
    gap = phrase_gap(words, {1})
    assert abs(gap - 0.06) < 1e-9


def test_pace():
    words = [Word(f"w{i}", i * 0.4, i * 0.4 + 0.3) for i in range(9)] + [Word("last", 3.7, 4.0)]
    assert abs(pace_wpm(words) - 150.0) < 1e-9


def test_pace_none_short():
    assert pace_wpm([Word("hi", 0.0, 0.2), Word("there", 0.3, 0.6)]) is None


def test_syllables():
    assert syllables("the") == 1
    assert syllables("garden") == 2
    assert syllables("rhythm") == 1
    assert syllables("beautiful") == 3


def test_sentence_ends():
    assert sentence_ends('He ran. "Stop!" she said; then left') == {1, 2, 4}


def test_one_letter_words_left_out_of_small_words():
    words = [Word("a", 0.0, 0.02), Word("i", 0.1, 0.12), Word("garden", 0.2, 0.6), Word("roses", 0.7, 1.1)]
    assert small_word_share(words) is None


def test_phrase_gap_counts_occasional_pauses():
    # most words touch, one pause of 0.3 s inside the sentence: a median would say 0
    words = [Word("one", 0.0, 0.3), Word("two", 0.3, 0.6), Word("three", 0.6, 0.9), Word("four", 1.2, 1.5)]
    assert abs(phrase_gap(words, set()) - 0.1) < 1e-9


def _w(spec):
    return [Word(t, s, e) for t, s, e in spec]


def test_pause_spread_counts_colons_and_list_commas_as_commas():
    from balaur.prosody import pause_spread

    even = _w([("dead:", 0.0, 0.3), ("to", 0.5, 0.6), ("clerk,", 0.7, 1.0), ("the", 1.2, 1.3), ("end.", 1.4, 1.7),
               ("Then", 2.2, 2.4), ("it.", 2.5, 2.8), ("Now", 3.3, 3.5)])
    uneven = _w([("dead:", 0.0, 0.3), ("to", 0.7, 0.8), ("clerk,", 0.9, 1.2), ("the", 1.22, 1.3), ("end.", 1.4, 1.7),
                 ("Then", 2.2, 2.4), ("it.", 2.5, 2.8), ("Now", 3.55, 3.7)])
    assert pause_spread(even) < 0.01
    assert pause_spread(uneven) > 0.1


def test_pause_spread_needs_two_pauses_of_a_kind():
    from balaur.prosody import pause_spread

    assert pause_spread(_w([("one,", 0.0, 0.3), ("two.", 0.5, 0.8), ("Three", 1.2, 1.5)])) is None


def test_split_pause_is_the_pause_around_the_speech_tag():
    from balaur.prosody import split_pause

    words = _w([('"Well,"', 0.0, 0.4), ("said", 0.6, 0.8), ("Matthew,", 0.8, 1.2), ('"I', 1.5, 1.6),
                ("suppose.\"", 1.6, 2.1)])
    assert abs(split_pause(words) - 0.25) < 1e-9
    assert split_pause(_w([("plain", 0.0, 0.3), ("words.", 0.4, 0.8)])) is None


def test_burst_spread_sees_a_missing_release():
    import numpy as np

    from balaur.prosody import final_stop_bursts

    rate = 24000
    rng = np.random.default_rng(0)
    wav = np.zeros(rate * 3, dtype=np.float32)
    words = _w([("book", 0.2, 0.6), ("took", 1.2, 1.6), ("it", 2.2, 2.6)])
    for w in words:
        a, b = int(w.start * rate), int(w.end * rate)
        wav[a:b] = 0.3 * np.sin(np.arange(b - a) * 2 * np.pi * 200 / rate)
    for w in words[:2]:  # crisp releases on the first two, none on "it"
        b = int(w.end * rate)
        wav[b - 240:b + 240] += 0.3 * rng.standard_normal(480).astype(np.float32)
    bursts = final_stop_bursts(wav, rate, words)
    assert [t for t, _ in bursts] == ["book", "took", "it"]
    assert bursts[0][1] > bursts[2][1] + 10


def _frames(spans):
    """10 ms pitch frames: (start, end, Hz) spans, NaN (unvoiced) elsewhere."""
    import math

    times = [i * 0.01 for i in range(int(spans[-1][1] * 100) + 10)]
    hz = [next((f for s, e, f in spans if s <= t < e), math.nan) for t in times]
    return times, hz


def test_pitch_rise_finds_the_phrase_that_jumps():
    from balaur.prosody import pitch_rise

    # "Well now, ... slowly." at 200 Hz, then "I suppose I could take you home" an octave up, then back
    words = [Word("well", 0.0, 0.3), Word("now,", 0.3, 0.6), Word("slowly.", 0.7, 1.2),
             Word("I", 1.8, 1.9), Word("suppose", 1.9, 2.3), Word("home", 2.3, 2.6),
             Word("with", 2.9, 3.1), Word("me", 3.1, 3.3), Word("come.", 3.3, 3.8)]
    times, hz = _frames([(0.0, 1.2, 200.0), (1.8, 2.6, 400.0), (2.9, 3.8, 200.0)])
    assert abs(pitch_rise(times, hz, words) - 12.0) < 0.01


def test_pitch_rise_is_zero_for_a_steady_voice():
    from balaur.prosody import pitch_rise

    words = [Word("one", 0.0, 0.4), Word("two.", 0.4, 0.8), Word("three", 1.3, 1.7), Word("four.", 1.7, 2.1)]
    times, hz = _frames([(0.0, 2.1, 210.0)])
    assert pitch_rise(times, hz, words) == 0.0


def test_pitch_rise_needs_voiced_frames():
    from balaur.prosody import pitch_rise

    import math
    words = [Word("one", 0.0, 0.4), Word("two.", 0.4, 0.8)]
    assert pitch_rise([0.0, 0.01], [math.nan, math.nan], words) is None
