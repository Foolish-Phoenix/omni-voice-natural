import re

from balaur import velvet_cast as vc


def test_every_character_has_a_bank_id_a_gender_and_a_line():
    ids = [c[0] for c in vc.CHARACTERS]
    assert len(set(ids)) == len(ids)
    for cid, gender, describe, who, how, line in vc.CHARACTERS:
        assert re.match(r"^[mf]\d{2}$", cid) and gender == ("male" if cid[0] == "m" else "female")
        assert describe and who and how and len(line.split()) >= 20
        assert vc.bank_entry(cid, gender, describe)["notes"] == "velvet doing the voice"
