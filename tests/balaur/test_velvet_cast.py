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


def _take(folder, name, audio, rate=24000, with_velvet=True):
    import soundfile as sf
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(str(folder / f"{name}.wav"), audio, rate)
    (folder / f"{name}.txt").write_text("words\n")
    if with_velvet:
        sf.write(str(folder / f"{name}-as-velvet.wav"), audio, rate)


def test_the_cast_is_chosen_as_the_user_said_and_the_least_flat_take_for_the_rest(tmp_path):
    import json

    import numpy as np
    rate = 24000
    t = np.arange(rate * 3) / rate
    flat = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    lively = (0.3 * np.sin(2 * np.pi * (200 * t + 40 * np.sin(2 * np.pi * 1.5 * t) / (2 * np.pi * 1.5)))).astype(np.float32)
    _take(tmp_path / "takes-2", "m22-1-long", flat, with_velvet=False)
    _take(tmp_path / "takes", "f21-3", flat)          # round 2 left in takes (the user moves them by hand)
    _take(tmp_path / "takes-2", "f21-4", lively)
    _take(tmp_path / "takes-2", "f24-3", lively)      # left out: velvet reads her
    picked = vc.auto_pick(str(tmp_path))
    assert picked == ["m22-1-long", "f21-4"]
    bank = json.loads((tmp_path / "voicebank.json").read_text())
    assert bank["speaker"] == "velvet" and bank["auto"] is True
    assert [(v["id"], v["own"]) for v in bank["voices"]] == [("m22", False), ("f21", False)]
    assert (tmp_path / "clips" / "f21.wav").exists() and (tmp_path / "clips" / "m22.txt").exists()


def test_a_cast_picked_by_hand_is_kept(tmp_path):
    (tmp_path / "voicebank.json").write_text('{"speaker": "velvet", "picked": true, "voices": [{"id": "f23", "take": "f23-5"}]}')
    assert vc.auto_pick(str(tmp_path)) == ["f23-5"]
