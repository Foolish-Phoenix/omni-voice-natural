"""Character voices test: Lyra reads one dialogue scene several ways, so the user can hear which way of
"putting on" a voice for each character sounds most like a real audiobook narrator.

    python -m balaur.voices_test --model /work/merged/lyra-r3 --voices /voices --out /work/voices-test \\
        [--cast matthew=m04,anne=f12,marilla=f07]

  1-plain            each paragraph whole, as the books are read now
  2-pitch            quotes on their own; each character's quotes shifted in pitch (formants kept) and pace
  3-acted            quotes on their own; OmniVoice told who speaks (e.g. "male, elderly, low pitch"), Lyra's clip kept
  4-acted-pitch      3 plus half of 2's pitch shift, to keep each character steady
  5-cast-readers     each character a voice from the voice bank (balaur.voicebank, --cast), Lyra narrates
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
FADE_IN_S = 0.01          # every piece fades in and out, so a cut edge never clicks
FADE_OUT_S = 0.02
HIGHPASS_HZ = 80          # below this: rumble and mic pops, not voice
HALF = 0.5                # 4-acted-pitch: share of 2's shift
STRONG_GUIDANCE = 2.0     # 7-acted-strong-g2: guidance on the character lines
CLIP_S = 9.0              # 5-cast-readers: a reader's clip, as close to this as there is
CLIP_RANGE_S = (5.0, 14.0)
NARRATOR = "lyra"
VARIANTS = ("plain", "pitch", "acted", "acted-pitch", "cast-readers", "acted-strong", "acted-strong-g2")

# a piece ends its sentence: . ! ? or … , maybe followed by a closing quote. Example: 'he said shyly.' 'Gables?"'
CLOSES = re.compile(r"[.!?…][\"”’]?$")
# a voice bank id: m or f and two digits. Example: 'm04' 'f12'
BANK_ID = re.compile(r"^[mf]\d{2}$")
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


def piece_filter(semitones: float, tempo: float) -> str:
    """ffmpeg filters for every piece: rumble and mic pops below HIGHPASS_HZ out (readers' home recordings carry
    them into a cloned voice), then a pitch shift that keeps the voice's formants when one is asked for."""
    chain = f"highpass=f={HIGHPASS_HZ}"
    if semitones == 0 and tempo == 1.0:
        return chain
    return chain + f",rubberband=pitch={2 ** (semitones / 12):.6f}:tempo={tempo:.6f}:formant=preserved"


def fade(audio: np.ndarray, rate: int) -> np.ndarray:
    """Short fades at both ends, so a piece that stops while still loud does not click."""
    out = audio.astype(np.float32).copy()
    fade_in, fade_out = int(FADE_IN_S * rate), int(FADE_OUT_S * rate)
    out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, endpoint=False, dtype=np.float32)
    out[len(out) - fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return out


def finish(audio: np.ndarray, rate: int, semitones: float, tempo: float, scratch: str) -> np.ndarray:
    """A trimmed piece made ready to join: filtered (piece_filter) and faded at its ends."""
    import soundfile as sf

    src, dst = os.path.join(scratch, "in.wav"), os.path.join(scratch, "out.wav")
    sf.write(src, audio, rate, subtype="FLOAT")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-af", piece_filter(semitones, tempo),
                    "-c:a", "pcm_f32le", dst], check=True)
    out, _ = sf.read(dst, dtype="float32")
    return fade(out, rate)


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


def parse_cast(text: str) -> dict:
    """"matthew=m04,anne=f12,marilla=f07" -> character: voice bank id; every character, bank ids only."""
    pairs = dict(p.strip().split("=", 1) for p in text.split(",") if "=" in p)
    pairs = {k.strip(): v.strip() for k, v in pairs.items()}
    if set(pairs) != set(CAST) or not all(BANK_ID.match(v) for v in pairs.values()):
        raise ValueError(f"Name a voice bank id for each of {', '.join(CAST)}, e.g. matthew=m04,anne=f12,marilla=f07")
    return pairs


def pick_clip(lengths: dict) -> Optional[str]:
    """The recording (id: seconds) closest to CLIP_S within CLIP_RANGE_S, or None."""
    low, high = CLIP_RANGE_S
    fits = [(abs(s - CLIP_S), uid) for uid, s in lengths.items() if low <= s <= high]
    return min(fits)[1] if fits else None


def todo(existing: list, recast: bool = False) -> list:
    """(number, variant) still to read: a file already there is kept, except the cast's when a cast is chosen."""
    return [(n, v) for n, v in enumerate(VARIANTS, 1)
            if f"{n}-{v}.wav" not in existing or (recast and v == "cast-readers")]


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
    ap.add_argument("--bank", default="/work/voicebank", help="the voice bank (balaur.voicebank), for 5-cast-readers")
    ap.add_argument("--cast", default="", help="voice bank ids per character, e.g. matthew=m04,anne=f12,marilla=f07")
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
    chosen = parse_cast(args.cast) if args.cast else {}
    work = todo(os.listdir(args.out), recast=bool(chosen))
    if not chosen:
        work = [(n, v) for n, v in work if v != "cast-readers"]
    cast = {c: VoiceClonePrompt.load(os.path.join(args.bank, "prompts", f"{vid}.pt")) for c, vid in chosen.items()}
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
                pieces.append((finish(audio, rate, job.semitones, job.tempo, scratch), job.gap))
            path = os.path.join(args.out, f"{n}-{variant}.wav")
            sf.write(path, join(pieces, rate), rate)
            print(f"Read: {n}-{variant}", flush=True)
    print(f"Done - listen in {args.out}", flush=True)


if __name__ == "__main__":
    main()
