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
