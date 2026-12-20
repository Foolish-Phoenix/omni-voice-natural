"""Balaur – Expresso's improvised dialogues as training lines for Lyra's second round (run on the PC).

Expresso (Meta, CC BY-NC 4.0 – personal use) has 30 h of unscripted two-person dialogue, one actor per stereo
channel, but no transcripts. This module
  1. streams the 36 GB archive once and keeps only the channels in natural styles, cut at Expresso's own
     voice-activity segments, as 24 kHz mono (the archive itself never lands on disk);
  2. transcribes each stretch with Whisper (nudged to keep "um", "like", "you know"), drops unsure ones and cuts
     the rest into pieces of at most 15 s at the speaker's own pauses.
Lyra is speaker ex02; her lines can be repeated in training so round 2 keeps her voice.

  python -m balaur.expresso --work /work/expresso
"""
import argparse
import io
import os
import re
import tarfile
import urllib.request
from typing import Callable

ARCHIVE_URL = "https://dl.fbaipublicfiles.com/textless_nlp/expresso/data/expresso.tar"
VAD_FILE = os.path.join(os.path.dirname(__file__), "expresso", "VAD_segments.txt")
# Natural talk only: no "enunciated" (the over-careful sound round 2 removes), shouting ("projected"), whispering,
# rushing, sleepy mumbling, non-verbal sounds, animal or child voices.
KEEP_STYLES = frozenset({"default", "calm", "narration", "happy", "sad", "sympathetic", "laughing", "sarcastic",
                         "confused", "awe", "bored", "desire", "fearful", "disgusted", "angry"})
RATE = 24000
NAME = re.compile(r"^(ex0\d)-(ex0\d)_([a-z-]+)_\d+$")
SEGMENT = re.compile(r"\(([\d.]+), ([\d.]+)\)")
PIECE = re.compile(r"^(ex0\d)-(ex0\d)_[a-z-]+_\d+_c(\d)_\d+_\d+$")
MAX_S = 15.0
MIN_S = 1.0
ALWAYS_SPLIT_S = 1.0    # a pause this long inside a piece is a new piece
MIN_LOGPROB = -0.8
MAX_NO_SPEECH = 0.5
WHISPER = "medium.en"
# Whisper leaves fillers out unless its prompt shows them; the text has to match what is said
FILLERS_PROMPT = "Um, so, like, I mean, uh, you know, yeah. Hmm, okay."


def channel_plan(vad_path: str = VAD_FILE, keep: frozenset = KEEP_STYLES) -> dict:
    """file stem -> [(channel index, speaker, style, [(start, end), ...]), ...] for channels in a kept style."""
    plan = {}
    with open(vad_path) as fh:
        for line in fh:
            if line.startswith("#") or "\t" not in line:
                continue
            name, segs = line.rstrip("\n").split("\t", 1)
            stem, _, channel = name.partition("/")
            m = NAME.match(stem)
            if not m or channel not in ("channel1", "channel2"):
                continue
            styles = m[3].split("-")
            styles = styles * 2 if len(styles) == 1 else styles
            ch = 0 if channel == "channel1" else 1
            if styles[ch] not in keep:
                continue
            spans = [(float(a), float(b)) for a, b in SEGMENT.findall(segs)]
            plan.setdefault(stem, []).append((ch, m[1 + ch], styles[ch], spans))
    for channels in plan.values():
        channels.sort()
    return plan


def _done_marker(work: str, stem: str) -> str:
    return os.path.join(work, "done", stem)


def stream_dialogues(open_stream: Callable, plan: dict, work: str) -> None:
    """Read the archive as a stream; for each planned file not done yet, write its kept channels' segments."""
    import soundfile as sf
    import torch
    import torchaudio

    os.makedirs(os.path.join(work, "seg"), exist_ok=True)
    os.makedirs(os.path.join(work, "done"), exist_ok=True)
    todo = {s for s in plan if not os.path.exists(_done_marker(work, s))}
    complete = _done_marker(work, ".complete")  # a whole pass read: files the archive lacks are not re-sought
    if not todo or os.path.exists(complete):
        return
    with open_stream() as fh, tarfile.open(fileobj=fh, mode="r|*") as tar:
        for member in tar:
            stem = os.path.splitext(os.path.basename(member.name))[0]
            if not member.isfile() or stem not in todo:
                continue
            audio, rate = sf.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32", always_2d=True)
            for ch, _speaker, _style, spans in plan[stem]:
                mono = torchaudio.functional.resample(torch.from_numpy(audio[:, ch].copy()), rate, RATE).numpy()
                for k, (start, end) in enumerate(spans):
                    part = mono[int(start * RATE):int(end * RATE)]
                    if len(part):
                        sf.write(os.path.join(work, "seg", f"{stem}_c{ch}_{k}.wav"), part, RATE, subtype="PCM_16")
            open(_done_marker(work, stem), "w").close()
            todo.discard(stem)
            print(f"{stem}: {len(plan[stem])} channel(s), {len(todo)} files to go", flush=True)
            if not todo:
                break
    open(complete, "w").close()


def pieces(words: list, max_s: float = MAX_S, min_s: float = MIN_S) -> list:
    """Whisper words -> [(start, end, text)], cut at the speaker's longest pauses so no piece exceeds max_s."""
    if not words:
        return []
    gaps = [(b.start - a.end, i + 1) for i, (a, b) in enumerate(zip(words, words[1:]))]
    long_pause = [i for g, i in gaps if g >= ALWAYS_SPLIT_S]
    span = words[-1].end - words[0].start
    if long_pause or span > max_s:
        fitting = [(g, i) for g, i in gaps if words[i - 1].end - words[0].start <= max_s]
        cut = long_pause[0] if long_pause else (max(fitting)[1] if fitting else 1)
        return pieces(words[:cut], max_s, min_s) + pieces(words[cut:], max_s, min_s)
    if span < min_s:
        return []
    return [(words[0].start, words[-1].end, "".join(w.word for w in words).strip())]


def transcribe(work: str, whisper, min_s: float = MIN_S, max_s: float = MAX_S) -> None:
    """Every segment once: Whisper with word times, unsure ones dropped, the rest cut into pieces in work/wav."""
    import soundfile as sf

    seg_dir, wav_dir, mark_dir = (os.path.join(work, d) for d in ("seg", "wav", "heard"))
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(mark_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(seg_dir) if n.endswith(".wav"))
    for count, name in enumerate(names, 1):
        stem = name[:-len(".wav")]
        mark = os.path.join(mark_dir, stem)
        if os.path.exists(mark):
            continue
        audio, rate = sf.read(os.path.join(seg_dir, name), dtype="float32")
        segments, _ = whisper.transcribe(_16k(audio, rate), language="en", beam_size=5, word_timestamps=True,
                                         initial_prompt=FILLERS_PROMPT, condition_on_previous_text=False)
        segments = list(segments)
        if segments and all(s.avg_logprob >= MIN_LOGPROB and s.no_speech_prob <= MAX_NO_SPEECH for s in segments):
            words = [w for s in segments for w in (s.words or [])]
            for n, (start, end, text) in enumerate(pieces(words, max_s, min_s)):
                out = os.path.join(wav_dir, f"{stem}_{n}")
                sf.write(out + ".wav.part", audio[int(start * rate):int(end * rate)], rate, format="WAV",
                         subtype="PCM_16")
                with open(out + ".txt", "w") as fh:
                    fh.write(text)
                os.replace(out + ".wav.part", out + ".wav")
        open(mark, "w").close()
        if count % 200 == 0:
            print(f"Heard {count} of {len(names)} stretches", flush=True)


def _16k(audio, rate: int):
    import torch
    import torchaudio

    return torchaudio.functional.resample(torch.from_numpy(audio), rate, 16000).numpy()


def manifest_items(work: str, lyra: str = "", lyra_times: int = 1) -> list:
    """(id, wav, times in train) for every piece; Lyra's own lines (speaker `lyra`) lyra_times over."""
    wav_dir = os.path.join(work, "wav")
    if not os.path.isdir(wav_dir):
        return []
    items = []
    for name in sorted(os.listdir(wav_dir)):
        stem = name[:-len(".wav")]
        m = PIECE.match(stem)
        if not name.endswith(".wav") or not m or not os.path.exists(os.path.join(wav_dir, stem + ".txt")):
            continue
        speaker = m[1 + int(m[3])]
        items.append((stem, os.path.join(wav_dir, name), lyra_times if speaker == lyra else 1))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default="/work/expresso")
    ap.add_argument("--url", default=ARCHIVE_URL)
    args = ap.parse_args()

    plan = channel_plan()
    stream_dialogues(lambda: urllib.request.urlopen(args.url, timeout=120), plan, args.work)
    from faster_whisper import WhisperModel

    transcribe(args.work, WhisperModel(WHISPER, device="cuda", compute_type="float16"))
    print(f"Expresso: {len(manifest_items(args.work))} dialogue pieces")


if __name__ == "__main__":
    main()
