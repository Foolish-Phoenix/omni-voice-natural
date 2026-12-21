"""Character voices test: Lyra reads one dialogue scene several ways, so the user can hear which way of
"putting on" a voice for each character sounds most like a real audiobook narrator.

    python -m balaur.voices_test --model /work/merged/lyra-r3 --voices /voices --data /work/data --out /work/voices-test

  1-plain            each paragraph whole, as the books are read now
  2-pitch            quotes on their own; each character's quotes shifted in pitch (formants kept) and pace
  3-acted            quotes on their own; OmniVoice told who speaks (e.g. "male, elderly, low pitch"), Lyra's clip kept
  4-acted-pitch      3 plus half of 2's pitch shift, to keep each character steady
  5-cast-readers     each character a real reader's voice (a LibriTTS-R clip from round 1's data), Lyra narrates
  6-acted-strong     3 with stronger descriptions ("very low pitch", "very high pitch")
  7-acted-strong-g2  6 with guidance 2.0 on the character lines, pushing harder towards the description

A file already there is kept, so a rerun only reads what is new (delete a file to read it again).

The scene is from Anne of Green Gables (L. M. Montgomery, 1908, public domain), shortened.
"""

import argparse
import os
import re
import subprocess
import tempfile
from typing import NamedTuple, Optional

import numpy as np

GUIDANCE = 1.5            # the Balaur server's setting
DENOISE = False           # the Balaur server's setting
SEED = 1234
PARAGRAPH_SEEDS = 100     # a paragraph's lines draw SEED + 100 * paragraph + line
JOIN_S = 0.12             # quote and speech tag inside one sentence
SENTENCE_S = 0.4
PARAGRAPH_S = 0.8
QUIET_DB = -45.0          # trim: frames below this at a piece's edges are silence
FRAME_S = 0.02
MARGIN_S = 0.03
HALF = 0.5                # 4-acted-pitch: share of 2's shift
STRONG_GUIDANCE = 2.0     # 7-acted-strong-g2: guidance on the character lines
CLIP_S = 9.0              # 5-cast-readers: a reader's clip, as close to this as there is
CLIP_RANGE_S = (5.0, 14.0)
MARILLA_RANK = 1          # 5-cast-readers: Marilla is the second-lowest woman (the lowest can sound like a man)
NARRATOR = "lyra"
VARIANTS = ("plain", "pitch", "acted", "acted-pitch", "cast-readers", "acted-strong", "acted-strong-g2")

# a piece ends its sentence: . ! ? or … , maybe followed by a closing quote. Example: 'he said shyly.' 'Gables?"'
CLOSES = re.compile(r"[.!?…][\"”’]?$")
# the next piece starts a new sentence: a capital or an opening quote. Example: '"It isn\'t heavy.' 'Matthew took'
OPENS = re.compile(r"^[\"“A-Z]")


class Part(NamedTuple):
    describe: str        # OmniVoice's voice description: only words it knows
    semitones: float     # 2-pitch: shift of Lyra's take
    tempo: float         # 2-pitch: pace (1.0 = as read)
    strong: str          # 6/7: the description pushed further


CAST = {
    "anne": Part("female, child, high pitch", 2.5, 1.07, "female, child, very high pitch"),
    "matthew": Part("male, elderly, low pitch", -3.0, 0.93, "male, elderly, very low pitch"),
    "marilla": Part("female, middle-aged, low pitch", -1.5, 1.0, "female, middle-aged, very low pitch"),
}

SCENE = [
    [(NARRATOR, "Matthew Cuthbert walked up the platform to the little girl, and before he could speak "
                "she stood up and held out a thin brown hand.")],
    [("anne", '"I suppose you are Mister Matthew Cuthbert of Green Gables?"'),
     (NARRATOR, "she said in a peculiarly clear, sweet voice."),
     ("anne", '"I\'m very glad to see you. I was beginning to be afraid you weren\'t coming for me."')],
    [(NARRATOR, "Matthew took the scrawny little hand awkwardly in his.")],
    [("matthew", '"I\'m sorry I was late,"'),
     (NARRATOR, "he said shyly."),
     ("matthew", '"Come along. The horse is over in the yard. Give me your bag."')],
    [("anne", '"Oh, I can carry it,"'),
     (NARRATOR, "the child responded cheerfully."),
     ("anne", '"It isn\'t heavy. I\'ve got all my worldly goods in it, but it isn\'t heavy."')],
    [(NARRATOR, "Marilla came briskly forward as Matthew opened the door. But when her eyes fell on the odd "
                "little figure, she stopped short in amazement.")],
    [("marilla", '"Matthew Cuthbert, who\'s that?"'),
     (NARRATOR, "she exclaimed."),
     ("marilla", '"Where is the boy?"')],
    [("matthew", '"There wasn\'t any boy,"'),
     (NARRATOR, "said Matthew wretchedly."),
     ("matthew", '"There was only her."')],
]


class Job(NamedTuple):
    text: str
    speaker: str
    describe: Optional[str]   # voice description for OmniVoice, None = Lyra as she is
    clip: bool                # read with Lyra's clip (False: the character's own voice, 5-cast)
    semitones: float
    tempo: float
    seed: int
    gap: float                # silence after this piece
    guidance: Optional[float] = None  # None = the run's guidance


def _gap(lines: list, i: int) -> float:
    if i == len(lines) - 1:
        return PARAGRAPH_S
    ends = CLOSES.search(lines[i][1]) and OPENS.search(lines[i + 1][1])
    return SENTENCE_S if ends else JOIN_S


def _line(variant: str, speaker: str, text: str, seed: int, gap: float) -> Job:
    part = CAST.get(speaker)
    if part is None:
        return Job(text, speaker, None, True, 0, 1.0, seed, gap)
    shapes = {
        "pitch": (None, True, part.semitones, part.tempo, None),
        "acted": (part.describe, True, 0, 1.0, None),
        "acted-pitch": (part.describe, True, part.semitones * HALF, 1.0, None),
        "cast-readers": (None, False, 0, 1.0, None),
        "acted-strong": (part.strong, True, 0, 1.0, None),
        "acted-strong-g2": (part.strong, True, 0, 1.0, STRONG_GUIDANCE),
    }
    describe, clip, semitones, tempo, guidance = shapes[variant]
    return Job(text, speaker, describe, clip, semitones, tempo, seed, gap, guidance)


def jobs(variant: str) -> list:
    """The pieces a variant reads, in order."""
    if variant not in VARIANTS:
        raise KeyError(variant)
    if variant == "plain":
        return [Job(" ".join(t for _, t in lines), NARRATOR, None, True, 0, 1.0, SEED + PARAGRAPH_SEEDS * p,
                    PARAGRAPH_S) for p, lines in enumerate(SCENE)]
    return [_line(variant, speaker, text, SEED + PARAGRAPH_SEEDS * p + i, _gap(lines, i))
            for p, lines in enumerate(SCENE) for i, (speaker, text) in enumerate(lines)]


def shift_filter(semitones: float, tempo: float) -> str:
    """ffmpeg's rubberband filter for a pitch shift that keeps the voice's formants; '' when nothing changes."""
    if semitones == 0 and tempo == 1.0:
        return ""
    return f"rubberband=pitch={2 ** (semitones / 12):.6f}:tempo={tempo:.6f}:formant=preserved"


def shift(audio: np.ndarray, rate: int, semitones: float, tempo: float, scratch: str) -> np.ndarray:
    import soundfile as sf

    chain = shift_filter(semitones, tempo)
    if not chain:
        return audio
    src, dst = os.path.join(scratch, "in.wav"), os.path.join(scratch, "out.wav")
    sf.write(src, audio, rate, subtype="FLOAT")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-af", chain, "-c:a", "pcm_f32le", dst],
                   check=True)
    out, _ = sf.read(dst, dtype="float32")
    return out


def trim(audio: np.ndarray, rate: int) -> np.ndarray:
    """Cut silence off both ends, keeping a short margin; silence alone stays as it is."""
    frame = int(FRAME_S * rate)
    frames = len(audio) // frame
    if frames == 0:
        return audio
    rms = np.sqrt(np.mean(audio[:frames * frame].reshape(frames, frame) ** 2, axis=1))
    loud = np.flatnonzero(20 * np.log10(np.maximum(rms, 1e-10)) > QUIET_DB)
    if len(loud) == 0:
        return audio
    margin = int(MARGIN_S * rate)
    start = max(0, loud[0] * frame - margin)
    end = min(len(audio), (loud[-1] + 1) * frame + margin)
    return audio[start:end]


def join(pieces: list, rate: int) -> np.ndarray:
    """Pieces (audio, gap after it in s) one after another."""
    return np.concatenate([np.concatenate([a, np.zeros(int(round(g * rate)), dtype=np.float32)])
                           for a, g in pieces]).astype(np.float32)


def pick_readers(rows: list, available: set) -> dict:
    """Round 1's readers (readers.tsv rows) with clips on the PC -> character: speaker id.
    Matthew the lowest man, Anne the highest woman, Marilla the second-lowest woman."""
    def by_pitch(gender: str) -> list:
        found = [r for r in rows if r["gender"] == gender and r["speaker_id"] in available]
        return [r["speaker_id"] for r in sorted(found, key=lambda r: float(r["pitch_hz"]))]

    men, women = by_pitch("m"), by_pitch("f")
    return {"matthew": men[0], "anne": women[-1], "marilla": women[min(MARILLA_RANK, len(women) - 2)]}


def pick_clip(lengths: dict) -> Optional[str]:
    """The recording (id: seconds) closest to CLIP_S within CLIP_RANGE_S, or None."""
    low, high = CLIP_RANGE_S
    fits = [(abs(s - CLIP_S), uid) for uid, s in lengths.items() if low <= s <= high]
    return min(fits)[1] if fits else None


def todo(existing: list) -> list:
    """(number, variant) still to read: a file already there is kept."""
    return [(n, v) for n, v in enumerate(VARIANTS, 1) if f"{n}-{v}.wav" not in existing]


def _reader_voices(model, data: str, here: str) -> dict:
    """5-cast-readers: each character's voice from one of round 1's readers."""
    import csv

    import soundfile as sf

    wav_dir = os.path.join(data, "wav")
    clips = {}
    for name in os.listdir(wav_dir):
        if name.endswith(".wav"):
            clips.setdefault(name.split("_")[0], []).append(name[:-len(".wav")])
    with open(os.path.join(here, "selection", "readers.tsv")) as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    voices = {}
    for character, speaker in pick_readers(rows, set(clips)).items():
        lengths = {u: sf.info(os.path.join(wav_dir, u + ".wav")).duration for u in clips[speaker]}
        uid = pick_clip(lengths)
        if uid is None:
            raise SystemExit(f"No clip of 5-14 s for reader {speaker} ({character})")
        with open(os.path.join(wav_dir, uid + ".txt")) as fh:
            text = fh.read().strip()
        voices[character] = model.create_voice_clone_prompt(ref_audio=os.path.join(wav_dir, uid + ".wav"),
                                                            ref_text=text)
        print(f"{character}: LibriTTS-R reader {speaker}, clip {uid} ({lengths[uid]:.1f} s)", flush=True)
    return voices


def main() -> None:
    import torch

    with torch.inference_mode():
        _render()


def _render() -> None:
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig, VoiceClonePrompt

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="a merged model folder, e.g. /work/merged/lyra-r3")
    ap.add_argument("--voices", default="/voices")
    ap.add_argument("--data", default="/work/data", help="round 1's recordings (data/wav), for 5-cast-readers")
    ap.add_argument("--out", default="/work/voices-test")
    ap.add_argument("--guidance", type=float, default=GUIDANCE)
    ap.add_argument("--device", default="cuda:0", help="cpu for a slow check without a graphics card")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model = OmniVoice.from_pretrained(args.model, device_map=args.device,
                                      dtype=torch.float32 if args.device == "cpu" else torch.float16)
    lyra = VoiceClonePrompt.load(os.path.join(args.voices, "lyra-ov.pt"))
    configs = {g: OmniVoiceGenerationConfig(guidance_scale=g, denoise=DENOISE)
               for g in (args.guidance, STRONG_GUIDANCE)}
    work = todo(os.listdir(args.out))
    readers = any(v == "cast-readers" for _, v in work)
    cast = _reader_voices(model, args.data, os.path.dirname(__file__)) if readers else {}
    rate = model.sampling_rate
    with tempfile.TemporaryDirectory() as scratch:
        for n, variant in work:
            pieces = []
            for job in jobs(variant):
                torch.manual_seed(job.seed)
                prompt = lyra if job.clip else cast[job.speaker]
                config = configs[job.guidance or args.guidance]
                audio = model.generate(text=job.text, voice_clone_prompt=prompt, instruct=job.describe,
                                       generation_config=config)[0]
                audio = trim(np.asarray(audio, dtype=np.float32).squeeze(), rate)
                pieces.append((shift(audio, rate, job.semitones, job.tempo, scratch), job.gap))
            path = os.path.join(args.out, f"{n}-{variant}.wav")
            sf.write(path, join(pieces, rate), rate)
            print(f"Read: {n}-{variant}", flush=True)
    print(f"Done - listen in {args.out}", flush=True)


if __name__ == "__main__":
    main()
