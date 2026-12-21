"""Character voices test: one scene, read five ways (Balaur fork)."""

import shutil

import numpy as np
import pytest

from balaur import voices_test as vt
from omnivoice.utils.voice_design import _INSTRUCT_VALID_EN

RATE = 24000


def test_every_character_description_is_one_omnivoice_knows():
    for name, part in vt.CAST.items():
        for describe in (part.describe, part.strong):
            items = [i.strip() for i in describe.split(",")]
            assert all(i in _INSTRUCT_VALID_EN for i in items), name


def test_plain_reads_each_paragraph_whole_in_lyras_voice():
    jobs = vt.jobs("plain")
    assert len(jobs) == len(vt.SCENE)
    assert jobs[1].text == ('"I suppose you are Mister Matthew Cuthbert of Green Gables?" she said in a peculiarly '
                            'clear, sweet voice. "I\'m very glad to see you. I was beginning to be afraid you '
                            'weren\'t coming for me."')
    assert all(j.describe is None and j.clip and j.semitones == 0 for j in jobs)


def test_pitch_shifts_only_the_characters():
    jobs = vt.jobs("pitch")
    matthew = [j for j in jobs if j.text == '"I\'m sorry I was late,"'][0]
    tag = [j for j in jobs if j.text == "he said shyly."][0]
    assert (matthew.semitones, matthew.tempo, matthew.describe) == (-3.0, 0.93, None)
    assert (tag.semitones, tag.tempo) == (0, 1.0)


def test_acted_describes_the_character_and_keeps_lyras_clip():
    jobs = vt.jobs("acted")
    matthew = [j for j in jobs if j.text == '"There was only her."'][0]
    assert (matthew.describe, matthew.clip, matthew.semitones) == ("male, elderly, low pitch", True, 0)


def test_acted_pitch_adds_half_the_shift():
    anne = [j for j in vt.jobs("acted-pitch") if j.text == '"Oh, I can carry it,"'][0]
    assert (anne.describe, anne.semitones, anne.tempo) == ("female, child, high pitch", 1.25, 1.0)


def test_cast_voices_characters_without_lyras_clip():
    jobs = vt.jobs("cast-readers")
    marilla = [j for j in jobs if j.text == '"Where is the boy?"'][0]
    narration = [j for j in jobs if j.text == "she exclaimed."][0]
    assert (marilla.clip, narration.clip) == (False, True)


def test_a_line_keeps_its_draw_in_every_variant():
    seeds = {j.text: j.seed for j in vt.jobs("pitch")}
    assert all(seeds[j.text] == j.seed for j in vt.jobs("acted"))


def test_gaps_short_inside_a_sentence_longer_between_sentences_longest_between_paragraphs():
    jobs = vt.jobs("pitch")
    said = [j for j in jobs if j.text == '"Oh, I can carry it,"'][0]
    cheerful = [j for j in jobs if j.text == "the child responded cheerfully."][0]
    last = [j for j in jobs if j.text == '"It isn\'t heavy. I\'ve got all my worldly goods in it, but it isn\'t heavy."'][0]
    assert (said.gap, cheerful.gap, last.gap) == (vt.JOIN_S, vt.SENTENCE_S, vt.PARAGRAPH_S)


def test_unknown_variant_is_refused():
    with pytest.raises(KeyError):
        vt.jobs("loud")


def test_shift_filter():
    assert vt.shift_filter(-3.0, 0.93) == "rubberband=pitch=0.840896:tempo=0.930000:formant=preserved"
    assert vt.shift_filter(0, 1.0) == ""


def test_trim_drops_quiet_edges_and_keeps_a_margin():
    voice = 0.3 * np.sin(np.arange(RATE) * 2 * np.pi * 220 / RATE)
    audio = np.concatenate([np.zeros(RATE // 2), voice, np.zeros(RATE // 2)]).astype(np.float32)
    trimmed = vt.trim(audio, RATE)
    margin = int(vt.MARGIN_S * RATE)
    assert abs(len(trimmed) - (RATE + 2 * margin)) <= int(vt.FRAME_S * RATE)


def test_trim_keeps_silence_as_it_is():
    assert len(vt.trim(np.zeros(RATE, dtype=np.float32), RATE)) == RATE


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_shift_raises_a_tone_by_an_octave(tmp_path):
    tone = (0.3 * np.sin(np.arange(RATE) * 2 * np.pi * 220 / RATE)).astype(np.float32)
    shifted = vt.shift(tone, RATE, 12.0, 1.0, str(tmp_path))
    spectrum = np.abs(np.fft.rfft(shifted))
    peak_hz = np.argmax(spectrum) * RATE / len(shifted)
    assert abs(peak_hz - 440) < 15


def test_join_puts_the_gaps_between_pieces():
    one = np.ones(100, dtype=np.float32)
    joined = vt.join([(one, 0.01), (one, 0.02)], 1000)
    assert len(joined) == 100 + 10 + 100 + 20


def test_acted_strong_pushes_the_description():
    matthew = [j for j in vt.jobs("acted-strong") if j.text == '"There was only her."'][0]
    tag = [j for j in vt.jobs("acted-strong") if j.text == "he said shyly."][0]
    assert (matthew.describe, matthew.guidance) == ("male, elderly, very low pitch", None)
    assert (tag.describe, tag.guidance) == (None, None)


def test_acted_strong_g2_raises_guidance_on_character_lines_only():
    jobs = vt.jobs("acted-strong-g2")
    anne = [j for j in jobs if j.text == '"Oh, I can carry it,"'][0]
    tag = [j for j in jobs if j.text == "the child responded cheerfully."][0]
    assert (anne.describe, anne.guidance, tag.guidance) == ("female, child, very high pitch", 2.0, None)


READERS = [
    {"speaker_id": "11", "gender": "m", "pitch_hz": "130"},
    {"speaker_id": "12", "gender": "m", "pitch_hz": "98"},
    {"speaker_id": "13", "gender": "m", "pitch_hz": "92"},   # no clips on the PC
    {"speaker_id": "21", "gender": "f", "pitch_hz": "160"},
    {"speaker_id": "22", "gender": "f", "pitch_hz": "175"},
    {"speaker_id": "23", "gender": "f", "pitch_hz": "190"},
    {"speaker_id": "24", "gender": "f", "pitch_hz": "230"},
]


def test_readers_lowest_man_highest_woman_and_a_lower_woman():
    picked = vt.pick_readers(READERS, {"11", "12", "21", "22", "23", "24"})
    assert picked == {"matthew": "12", "anne": "24", "marilla": "22"}


def test_clip_closest_to_nine_seconds_within_bounds():
    lengths = {"a": 3.0, "b": 7.5, "c": 10.0, "d": 20.0}
    assert vt.pick_clip(lengths) == "c"
    assert vt.pick_clip({"a": 3.0, "d": 20.0}) is None


def test_existing_files_are_kept():
    assert vt.todo(["1-plain.wav", "5-cast.wav"]) == [(n, v) for n, v in enumerate(vt.VARIANTS, 1) if n != 1]
