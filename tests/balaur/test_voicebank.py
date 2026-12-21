"""Voice bank: readers spread over pitch, described for Claude to cast characters (Balaur fork)."""

import json

from balaur import voicebank as vb


def _rows(gender, pitches):
    return [{"speaker_id": f"{gender}{p}", "gender": gender, "pitch_hz": str(p), "wpm": "160"} for p in pitches]


def test_spread_takes_evenly_from_lowest_to_highest():
    rows = _rows("m", range(90, 140))  # 50 men, 90..139 Hz
    picked = vb.spread(rows, {r["speaker_id"] for r in rows}, "m", 5)
    assert [float(r["pitch_hz"]) for r in picked] == [90, 102, 114, 127, 139]


def test_spread_skips_readers_without_clips_and_takes_all_when_few():
    rows = _rows("f", [180, 190, 200])
    picked = vb.spread(rows, {"f180", "f200"}, "f", 15)
    assert [r["speaker_id"] for r in picked] == ["f180", "f200"]


def test_spread_leaves_out_voices_where_men_and_women_overlap():
    women, men = _rows("f", [166, 179, 185]), _rows("m", [120, 150, 162])
    every = {r["speaker_id"] for r in women + men}
    assert [r["speaker_id"] for r in vb.spread(women, every, "f", 15)] == ["f185"]
    assert [r["speaker_id"] for r in vb.spread(men, every, "m", 15)] == ["m120", "m150"]


def test_pitch_words_by_place_within_the_gender():
    assert [vb.pitch_word(i, 15) for i in (0, 3, 7, 11, 14)] == [
        "very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"]


def test_pace_words():
    assert [vb.pace_word(w) for w in (145.0, 160.0, 178.0)] == ["unhurried", "even pace", "brisk"]


def test_ids_say_gender_and_order():
    assert vb.voice_id("m", 0) == "m01" and vb.voice_id("f", 14) == "f15"


def test_entry_describes_the_voice():
    row = {"speaker_id": "5092", "gender": "m", "pitch_hz": "99", "wpm": "168.2"}
    e = vb.entry(row, 0, 15, "5092_1_000001_000001", "He went on.", 9.3, 2.84, "lively delivery")
    assert e == {"id": "m01", "gender": "male", "pitch": "very low pitch", "pitch_hz": 99.0,
                 "pace": "even pace", "wpm": 168.2, "delivery": "lively delivery", "liveliness": 2.84,
                 "describe": "male, very low pitch, even pace, lively delivery",
                 "notes": "", "source": "LibriTTS-R reader 5092 (CC BY 4.0)",
                 "clip": "clips/m01.wav", "clip_text": "He went on.", "clip_s": 9.3}


def test_notes_written_by_the_user_survive_a_rerun(tmp_path):
    path = tmp_path / "voicebank.json"
    path.write_text(json.dumps({"voices": [{"id": "m01", "notes": "gruff, older"}]}))
    fresh = [{"id": "m01", "notes": ""}, {"id": "m02", "notes": ""}]
    assert vb.keep_notes(fresh, str(path)) == [{"id": "m01", "notes": "gruff, older"}, {"id": "m02", "notes": ""}]


def test_keep_notes_without_a_file(tmp_path):
    fresh = [{"id": "f01", "notes": ""}]
    assert vb.keep_notes(fresh, str(tmp_path / "none.json")) == fresh


def test_spread_of_one_takes_the_middle():
    rows = _rows("m", [90, 100, 110])
    assert [r["speaker_id"] for r in vb.spread(rows, {"m90", "m100", "m110"}, "m", 1)] == ["m100"]


def test_liveliness_is_the_spread_of_pitch_in_semitones():
    import numpy as np

    assert vb.liveliness(np.array([100.0, np.nan, 200.0])) == 6.0
    assert vb.liveliness(np.array([np.nan, 120.0])) == 0.0


def test_candidates_are_the_clips_nearest_nine_seconds_in_range():
    lengths = {"a": 3.0, "b": 8.0, "c": 9.5, "d": 13.0, "e": 20.0}
    assert vb.candidates(lengths, 2) == ["c", "b"]


def test_the_most_typical_candidate_wins_not_the_liveliest():
    assert vb.typical({"b": 1.2, "c": 3.4, "d": 2.0, "e": 2.2, "f": 4.0}) == "e"
    assert vb.typical({}) is None


def test_delivery_words_by_liveliness_within_the_gender():
    assert [vb.delivery_word(i, 15) for i in (0, 7, 14)] == ["flat delivery", "even delivery", "lively delivery"]


def test_words_ignore_case_and_punctuation():
    assert vb.words("“Well, I never—expected it!” he said.") == ["well", "i", "never", "expected", "it", "he", "said"]
    assert vb.words("Isn't it 'fine'?") == ["isn't", "it", "fine"]


def test_a_clip_is_kept_only_when_its_words_are_what_is_heard():
    text = "He went on down the lane to the farm."
    assert vb.heard_right(text, " He went on down the lane to the farm.")
    assert vb.heard_right(text, "He went on down a lane to the farm")        # one word misheard in the middle
    assert not vb.heard_right(text, "He went on down the lane to the farm, thee'd.")  # a word the text leaves out
    assert not vb.heard_right(text, "And he went on down the lane to the farm.")
    assert not vb.heard_right(text, "He went down the lane farm.")


def test_clips_are_tried_most_typical_first():
    assert vb.by_typical({"b": 1.2, "c": 3.4, "d": 2.0, "e": 2.2, "f": 4.0}) == ["e", "d", "b", "c", "f"]


def test_the_clip_loses_its_rumble_before_cloning():
    assert vb.CLIP_FILTER == "highpass=f=80"
