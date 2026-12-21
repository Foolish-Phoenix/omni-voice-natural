"""Fantasy reading for the next round: lines and readers picked for pauses and cadence, above all around quotes."""

from balaur.pick_fantasy import choose_lines, line_kind, safe_id, score_readers
from balaur.prosody import Word, inphrase_gaps, tag_pauses


def _words(spec):
    """spec: (token, gap after) pairs; each word lasts 0.3 s."""
    out, t = [], 0.0
    for token, gap in spec:
        out.append(Word(token, t, t + 0.3))
        t += 0.3 + gap
    return out


def test_line_kinds_with_double_curly_and_single_quotes():
    assert line_kind('"Why, so I am!" said the King, "but you are very rude."') == "split"
    assert line_kind("‘Come in,’ said the witch, ‘and sit down.’") == "split"
    assert line_kind('"What?" he asked.') == "tagged"
    assert line_kind("Then the King said, “You are rude.”") == "lead"
    assert line_kind("“Go away.”") == "quote"
    assert line_kind("The dragon slept on its gold, and the knight, who was tired, waited by the cave for the dawn.") == "narration"
    assert line_kind("He slept.") is None
    assert line_kind("It cost 30 pieces of gold, the merchant said, and more besides.") is None  # digits cannot be aligned
    assert line_kind("The king's men didn't come, and the queen's guard waited all through the long night.") == "narration"


def test_gaps_inside_a_phrase_leave_out_punctuation():
    words = _words([("the", 0.05), ("old", 0.12), ("king,", 0.4), ("who", 0.0), ("slept.", 0.8), ("Then", 0.02), ("woke", 0)])
    assert [round(g, 2) for g in inphrase_gaps(words)] == [0.05, 0.12, 0.0, 0.02]


def test_pauses_where_a_quote_meets_its_speech_tag():
    split = _words([('"Why,', 0.1), ("so", 0.0), ("I", 0.0), ('am!"', 0.25), ("said", 0.05), ("the", 0.0), ("King,", 0.3),
                    ('"but', 0.05), ("rude.\"", 0)])
    assert [round(p, 2) for p in tag_pauses(split)] == [0.25, 0.3]
    tagged = _words([("‘What?’", 0.18), ("he", 0.0), ("asked.", 0)])
    assert [round(p, 2) for p in tag_pauses(tagged)] == [0.18]


def test_readers_scored_by_tight_phrases_natural_quote_pauses_and_pace():
    stats = {
        "even": {"wpm": 165, "inphrase_p90": 0.08, "tag": 0.25, "comma": 0.32, "spread": 0.08, "rise": 3.0, "lines": 10, "tags": 6},
        "gappy": {"wpm": 160, "inphrase_p90": 0.25, "tag": 0.6, "comma": 0.5, "spread": 0.2, "rise": 3.0, "lines": 10, "tags": 6},
        "fast": {"wpm": 210, "inphrase_p90": 0.05, "tag": 0.25, "comma": 0.3, "spread": 0.05, "rise": 3.0, "lines": 10, "tags": 6},
        "few": {"wpm": 160, "inphrase_p90": 0.05, "tag": 0.25, "comma": 0.3, "spread": 0.05, "rise": 3.0, "lines": 3, "tags": 1},
    }
    ranked = score_readers(stats)
    assert [r for r, _ in ranked] == ["even", "gappy"]


def test_lines_chosen_quotes_first_capped_per_reader_with_dark_fantasy_limited():
    lines = [  # id, reader, kind, seconds, group
        ("a1", "r1", "narration", 600.0, "fantasy"), ("a2", "r1", "split", 600.0, "fantasy"),
        ("a3", "r1", "tagged", 600.0, "fantasy"), ("a4", "r1", "quote", 600.0, "fantasy"),
        ("b1", "r2", "split", 600.0, "dark"), ("b2", "r2", "split", 600.0, "dark"), ("b3", "r2", "lead", 600.0, "fantasy"),
    ]
    chosen = choose_lines(lines, ["r1", "r2"], cap_seconds=1800.0, dark_share=0.25)
    ids = [c[0] for c in chosen]
    assert ids[:3] == ["a2", "a3", "a4"]           # r1: quotes first, narration over the 30 min cap
    assert "a1" not in ids
    assert ids.count("b1") + ids.count("b2") == 1   # dark fantasy held to a quarter or so
    assert "b3" in ids


def test_safe_ids_for_file_names():
    assert safe_id("medium/100/emerald_city_librivox_64kb_mp3/emeraldcity_01_baum_64kb_12") == \
        "medium__100__emerald_city_librivox_64kb_mp3__emeraldcity_01_baum_64kb_12"
    assert safe_id("2817_142371_000024_000000") == "2817_142371_000024_000000"
