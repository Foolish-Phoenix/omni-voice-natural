import numpy as np
import soundfile as sf

from balaur import taper


def test_a_picked_sample_is_written_back_tapered(tmp_path):
    path = str(tmp_path / "voice.wav")
    sf.write(path, np.full(24000, 0.3, dtype=np.float32), 24000)
    taper.main([path, path])
    audio, _ = sf.read(path, dtype="float32")
    assert abs(audio[0]) < 0.01 and abs(audio[-1]) < 0.01 and abs(audio[12000] - 0.3) < 0.01
