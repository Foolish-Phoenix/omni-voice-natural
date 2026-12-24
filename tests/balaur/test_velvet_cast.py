import re

from balaur import velvet_cast as vc


def test_every_character_has_a_bank_id_a_gender_and_a_line():
    ids = [c[0] for c in vc.CHARACTERS]
    assert len(set(ids)) == len(ids) and set(vc.REDO) <= set(ids)
    for cid, gender, describe, who, performance, hint, line in vc.CHARACTERS:
        assert re.match(r"^[mf]\d{2}$", cid) and gender == ("male" if cid[0] == "m" else "female")
        assert describe and who and performance and hint and len(line.split()) >= 20
    assert vc.characters_file()["characters"][0] == {"id": "m21", "gender": "male",
                                                     "describe": "gruff older man, deep and slow"}


def test_only_the_characters_not_kept_get_round_two_with_a_hint_instead_of_a_performance():
    assert [t for _, t in vc.takes_for("m22")] == [(1, 2)]
    rounds = vc.takes_for("f21")
    assert [t for _, t in rounds] == [(1, 2), (3, 4, 5)]
    hint = vc.direction(rounds[1][0], "a bright, quick young woman", "eager, words tumbling", "a touch lighter")
    assert "a touch lighter" in hint and "eager" not in hint and "never acted" in hint


def test_every_line_runs_about_fifteen_to_twenty_seconds_and_the_kept_takes_get_long_versions():
    for c in vc.CHARACTERS:
        assert 45 <= len(c[6].split()) <= 65
    assert vc.LONG == {"m22": (1, False), "m23": (2, True), "m24": (1, True)}


def test_a_take_says_the_words_it_was_made_with(tmp_path):
    (tmp_path / "m22-1.txt").write_text("Short old line.\n")
    assert vc.words_of(str(tmp_path / "m22-1"), "the long line") == "Short old line."
    assert vc.words_of(str(tmp_path / "f21-3"), "the long line") == "the long line"


def test_round_two_and_the_long_versions_go_in_takes_2():
    assert vc.FOLDERS[vc.PERFORMING] == "takes" and vc.FOLDERS[vc.HINTING] == "takes-2" and vc.LONG_FOLDER == "takes-2"
