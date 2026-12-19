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
