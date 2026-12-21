"""Character voices test: Lyra reads one dialogue scene five ways, so the user can hear which way of
"putting on" a voice for each character sounds most like a real audiobook narrator.

    python -m balaur.voices_test --model /work/merged/lyra-r3 --voices /voices --out /work/voices-test

  1-plain        each paragraph whole, as the books are read now
  2-pitch        quotes on their own; each character's quotes shifted in pitch (formants kept) and pace
  3-acted        quotes on their own; OmniVoice told who speaks (e.g. "male, elderly, low pitch"), Lyra's clip kept
  4-acted-pitch  3 plus half of 2's pitch shift, to keep each character steady
  5-cast         each character a voice of their own (made once from the description), Lyra narrates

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
CAST_LINE = "This is how I sound when I tell you something plainly, and when I ask you a question."
NARRATOR = "lyra"
VARIANTS = ("plain", "pitch", "acted", "acted-pitch", "cast")

# a piece ends its sentence: . ! ? or … , maybe followed by a closing quote. Example: 'he said shyly.' 'Gables?"'
CLOSES = re.compile(r"[.!?…][\"”’]?$")
# the next piece starts a new sentence: a capital or an opening quote. Example: '"It isn\'t heavy.' 'Matthew took'
OPENS = re.compile(r"^[\"“A-Z]")


class Part(NamedTuple):
    describe: str        # OmniVoice's voice description: only words it knows
    semitones: float     # 2-pitch: shift of Lyra's take
    tempo: float         # 2-pitch: pace (1.0 = as read)


CAST = {
    "anne": Part("female, child, high pitch", 2.5, 1.07),
    "matthew": Part("male, elderly, low pitch", -3.0, 0.93),
    "marilla": Part("female, middle-aged, low pitch", -1.5, 1.0),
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
        "pitch": (None, True, part.semitones, part.tempo),
        "acted": (part.describe, True, 0, 1.0),
        "acted-pitch": (part.describe, True, part.semitones * HALF, 1.0),
        "cast": (None, False, 0, 1.0),
    }
    describe, clip, semitones, tempo = shapes[variant]
    return Job(text, speaker, describe, clip, semitones, tempo, seed, gap)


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


def _cast_voices(model, config):
    """5-cast: each character's voice, made once from the description and kept as a clip."""
    import torch

    voices = {}
    for n, (name, part) in enumerate(CAST.items()):
        torch.manual_seed(SEED + n)
        audio = model.generate(text=CAST_LINE, instruct=part.describe, generation_config=config)[0]
        voices[name] = model.create_voice_clone_prompt(ref_audio=(audio, model.sampling_rate), ref_text=CAST_LINE)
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
    ap.add_argument("--out", default="/work/voices-test")
    ap.add_argument("--guidance", type=float, default=GUIDANCE)
    ap.add_argument("--device", default="cuda:0", help="cpu for a slow check without a graphics card")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model = OmniVoice.from_pretrained(args.model, device_map=args.device,
                                      dtype=torch.float32 if args.device == "cpu" else torch.float16)
    lyra = VoiceClonePrompt.load(os.path.join(args.voices, "lyra-ov.pt"))
    config = OmniVoiceGenerationConfig(guidance_scale=args.guidance, denoise=DENOISE)
    cast = _cast_voices(model, config)
    rate = model.sampling_rate
    with tempfile.TemporaryDirectory() as scratch:
        for n, variant in enumerate(VARIANTS, 1):
            pieces = []
            for job in jobs(variant):
                torch.manual_seed(job.seed)
                prompt = lyra if job.clip else cast[job.speaker]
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
