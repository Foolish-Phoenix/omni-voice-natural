"""Expresso's improvised dialogues for round 2: plan, stream, cut and transcribe (Balaur fork)."""
import io
import os
import tarfile
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from balaur.expresso import channel_plan, manifest_items, pieces, stream_dialogues, transcribe

VAD = """#VAD segments
ex01-ex02_default_001/channel1\t(0.5, 2.0) (3.0, 4.5)
ex01-ex02_default_001/channel2\t(2.1, 2.9)
ex04-ex02_enunciated_003/channel1\t(0.0, 1.0)
ex03-ex02_sympathetic-sad_002/channel1\t(0.0, 1.0)
ex03-ex02_sympathetic-sad_002/channel2\t(1.0, 2.0)
ex04-ex01_animal-animaldir_005/channel2\t(0.0, 1.0)
"""


def _vad(tmp_path):
    path = tmp_path / "vad.txt"
    path.write_text(VAD)
    return str(path)


def test_plan_keeps_natural_styles_per_channel(tmp_path):
    plan = channel_plan(_vad(tmp_path))
    assert set(plan) == {"ex01-ex02_default_001", "ex03-ex02_sympathetic-sad_002"}
    assert plan["ex01-ex02_default_001"] == [(0, "ex01", "default", [(0.5, 2.0), (3.0, 4.5)]),
                                             (1, "ex02", "default", [(2.1, 2.9)])]
    assert [c[:3] for c in plan["ex03-ex02_sympathetic-sad_002"]] == [(0, "ex03", "sympathetic"), (1, "ex02", "sad")]


def _words(spec):
    return [SimpleNamespace(word=w, start=s, end=e) for w, s, e in spec]


def test_pieces_split_at_pauses_and_stay_short():
    words = _words([(" Um,", 0.0, 0.3), (" yeah", 0.35, 0.6), (" so", 0.62, 0.8), (" I", 1.5, 1.6),
                    (" think", 1.65, 2.0), (" so.", 2.05, 2.4)])
    assert pieces(words, max_s=1.2, min_s=0.5) == [(0.0, 0.8, "Um, yeah so"), (1.5, 2.4, "I think so.")]
    assert pieces(words, max_s=15.0, min_s=0.5) == [(0.0, 2.4, "Um, yeah so I think so.")]


def test_pieces_drop_too_short():
    assert pieces(_words([(" Hm.", 0.0, 0.2)]), max_s=15.0, min_s=0.5) == []


def _tar(tmp_path):
    rate = 48000
    stereo = np.zeros((rate * 5, 2), dtype=np.float32)
    stereo[:, 0] = 0.1
    stereo[:, 1] = 0.2
    wav = io.BytesIO()
    sf.write(wav, stereo, rate, format="WAV", subtype="PCM_24")
    data = wav.getvalue()
    path = tmp_path / "expresso.tar"
    with tarfile.open(path, "w") as tar:
        for name in ("expresso/audio_48khz/conversational/ex01-ex02/default/ex01-ex02_default_001.wav",
                     "expresso/audio_48khz/conversational/ex04-ex02/enunciated/ex04-ex02_enunciated_003.wav"):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_stream_cuts_kept_channels_at_24k(tmp_path):
    plan = channel_plan(_vad(tmp_path))
    out = tmp_path / "work"
    stream_dialogues(lambda: open(_tar(tmp_path), "rb"), plan, str(out))
    segs = sorted(os.listdir(out / "seg"))
    assert segs == ["ex01-ex02_default_001_c0_0.wav", "ex01-ex02_default_001_c0_1.wav",
                    "ex01-ex02_default_001_c1_0.wav"]
    audio, rate = sf.read(out / "seg" / "ex01-ex02_default_001_c1_0.wav")
    assert rate == 24000 and audio.ndim == 1 and abs(len(audio) - 0.8 * 24000) < 50
    assert abs(audio[len(audio) // 2] - 0.2) < 0.01
    assert os.path.exists(out / "done" / "ex01-ex02_default_001")
    opened = []
    stream_dialogues(lambda: opened.append(1) or open(_tar(tmp_path), "rb"), plan, str(out))
    assert opened == []


class FakeWhisper:
    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, **kw):
        self.calls += 1
        assert isinstance(audio, np.ndarray) and kw["word_timestamps"]
        seg = SimpleNamespace(avg_logprob=-0.2, no_speech_prob=0.01,
                              words=_words([(" Oh,", 0.0, 0.3), (" you", 0.32, 0.45), (" know.", 0.47, 0.8)]))
        return iter([seg]), None


def test_transcribe_writes_pieces_once(tmp_path):
    seg = tmp_path / "seg"
    seg.mkdir()
    sf.write(seg / "ex01-ex02_default_001_c1_0.wav", np.zeros(24000, dtype=np.float32), 24000)
    whisper = FakeWhisper()
    transcribe(str(tmp_path), whisper, min_s=0.5)
    transcribe(str(tmp_path), whisper, min_s=0.5)
    assert whisper.calls == 1
    assert (tmp_path / "wav" / "ex01-ex02_default_001_c1_0_0.txt").read_text() == "Oh, you know."
    items = manifest_items(str(tmp_path), lyra="ex02", lyra_times=2)
    assert items == [("ex01-ex02_default_001_c1_0_0", str(tmp_path / "wav" / "ex01-ex02_default_001_c1_0_0.wav"), 2)]


def test_unsure_transcripts_are_dropped(tmp_path):
    seg = tmp_path / "seg"
    seg.mkdir()
    sf.write(seg / "ex01-ex02_default_001_c0_0.wav", np.zeros(24000, dtype=np.float32), 24000)

    class Unsure(FakeWhisper):
        def transcribe(self, audio, **kw):
            segs, info = super().transcribe(audio, **kw)
            s = next(segs)
            s.avg_logprob = -1.5
            return iter([s]), info

    transcribe(str(tmp_path), Unsure(), min_s=0.5)
    assert manifest_items(str(tmp_path)) == []
