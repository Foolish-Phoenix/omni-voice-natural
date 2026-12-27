import numpy as np
import soundfile as sf

from balaur import taper


def test_a_picked_sample_is_written_back_tapered(tmp_path):
    path = str(tmp_path / "voice.wav")
    sf.write(path, np.full(24000, 0.3, dtype=np.float32), 24000)
    taper.main([path, path])
    audio, _ = sf.read(path, dtype="float32")
    assert abs(audio[0]) < 0.01 and abs(audio[-1]) < 0.01 and abs(audio[12000] - 0.3) < 0.01


def test_dehum_turns_down_her_low_notes_and_keeps_the_rest(tmp_path):
    import shutil
    import pytest
    if not shutil.which("ffmpeg"):
        pytest.skip("no ffmpeg")
    from balaur import listening
    rate = 24000
    t = np.arange(rate) / rate
    low = (0.2 * np.sin(2 * np.pi * 170 * t)).astype(np.float32)
    high = (0.2 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    lo, hi = listening.dehummed(low, rate), listening.dehummed(high, rate)
    db = lambda a: 20 * np.log10(np.sqrt((a[2400:-2400] ** 2).mean()))
    assert db(lo) - db(low) < -4.5 and abs(db(hi) - db(high)) < 1.5 and len(lo) == len(low)
    path = str(tmp_path / "voice.wav")
    sf.write(path, low, rate)
    taper.main([path, path, "--dehum"])
    out, _ = sf.read(path, dtype="float32")
    assert db(out) - db(low) < -4.5


def test_tempo_makes_her_sample_slower(tmp_path):
    import shutil
    import pytest
    if not shutil.which("ffmpeg"):
        pytest.skip("no ffmpeg")
    path = str(tmp_path / "voice.wav")
    t = np.arange(24000) / 24000
    sf.write(path, (0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), 24000)
    taper.main([path, path, "--tempo", "0.95"])
    out, _ = sf.read(path, dtype="float32")
    assert abs(len(out) / 24000 - 1 / 0.95) < 0.03
