"""Book dialogue lines for round 2: quotes split by a speech tag (Balaur fork)."""
from balaur.pick_dialogue import dialogue_kind, relaxed_readers, choose_lines


def test_split_quote():
    assert dialogue_kind('"Well," said Matthew slowly, "I suppose I could take you home."') == "split"
    assert dialogue_kind('By the way," he added, "are you going anywhere to-night?"') == "split"
    assert dialogue_kind('"My Canada father does not forget," said the chief; "I thank him.') == "split"


def test_tag_after_quote():
    assert dialogue_kind('"What are you going to take?" he added, as the barkeeper leaned toward them.') == "tagged"


def test_plain_narration_and_bare_quotes_are_left_out():
    assert dialogue_kind("Marley was dead: to begin with.") is None
    assert dialogue_kind('"I thank him."') is None
    assert dialogue_kind('He called it "the old place" and laughed.') is None


def test_curly_quotes():
    assert dialogue_kind("\u201cWell,\u201d said Matthew, \u201cI suppose.\u201d") == "split"


def test_relaxed_readers_keep_the_lighter_half_at_a_normal_pace():
    stats = {"a": (0.60, 160.0), "b": (0.70, 160.0), "c": (0.80, 160.0), "d": (0.65, 200.0)}
    assert relaxed_readers(stats, wpm_range=(140.0, 185.0)) == {"a", "b"}


def test_choose_lines_splits_first_and_caps_each_reader():
    lines = [("1", "a", "split", 10.0), ("2", "a", "tagged", 10.0), ("3", "a", "split", 10.0), ("4", "b", "tagged", 5.0)]
    chosen = choose_lines(lines, readers={"a", "b"}, cap_seconds=20.0)
    assert [c[0] for c in chosen] == ["1", "3", "4"]


def test_choose_lines_skips_other_readers():
    assert choose_lines([("1", "z", "split", 5.0)], readers={"a"}, cap_seconds=60.0) == []
