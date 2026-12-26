"""The Qwen listening test's texts and joins (balaur.listening)."""

import numpy as np

from balaur import listening


def test_scene_paragraphs_are_read_whole_by_one_voice():
    paragraphs = listening.scene_paragraphs()
    assert paragraphs[0].startswith("Matthew Cuthbert walked up the platform")
    assert '"I suppose you are Mister Matthew Cuthbert of Green Gables?" she said in a peculiarly clear' in paragraphs[1]


def test_private_passages_win_over_the_public_ones(tmp_path):
    here = tmp_path / "here"
    here.mkdir()
    (here / "passages.txt").write_text("# note\nPublic one.\n\nPublic two.\n")
    assert listening.book_passages(str(tmp_path), str(here)) == ["Public one.", "Public two."]
    (tmp_path / "passages-private.txt").write_text("A.\n\nB.\n\nC.\n\nD.\n")
    assert listening.book_passages(str(tmp_path), str(here)) == ["A.", "B.", "C."]
    names = [n for n, _ in listening.readings(str(tmp_path), str(here))]
    assert names == ["scene", "passage-1", "passage-2", "passage-3"]


def test_trim_keeps_the_voice_and_a_little_margin():
    rate = 1000
    audio = np.concatenate([np.zeros(500), 0.5 * np.ones(1000), np.zeros(500)]).astype(np.float32)
    out = listening.trim(audio, rate)
    assert 1000 <= len(out) <= 1000 + 2 * int(rate * listening.MARGIN_S) + 2 * int(rate * listening.FRAME_S)
    assert listening.trim(np.zeros(100, dtype=np.float32), rate).shape == (100,)


def test_join_puts_a_paragraph_pause_between_paragraphs_only():
    rate = 1000
    out = listening.join([np.ones(100), np.ones(200)], rate)
    assert len(out) == 300 + int(rate * listening.PARAGRAPH_S)
    assert listening.join([], rate).size == 0


def test_words_per_minute():
    assert listening.words_per_minute(["Matthew's horse couldn't wait."], 2.0) == 120.0
    assert listening.words_per_minute(["x"], 0) == 0.0


def test_a_take_tapers_to_silence_instead_of_stopping_mid_breath():
    import numpy as np
    rate = 24000
    t = np.arange(rate) / rate
    voice = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    breath = (0.006 * np.random.default_rng(1).standard_normal(int(rate * 0.2))).astype(np.float32)   # about -44 dB
    audio = np.concatenate([np.zeros(rate // 2, dtype=np.float32), voice, breath, np.zeros(rate // 2, dtype=np.float32)])
    out = listening.trim(audio, rate)
    assert len(out) > rate + int(rate * 0.15)            # the breath is kept, not cut at the voice's end
    assert abs(out[-1]) < 1e-4 and np.abs(out[-20:]).max() < 0.002    # and fades out to nothing
    assert abs(out[0]) < 1e-4
