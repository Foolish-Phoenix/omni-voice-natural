"""Candidates for a longer base clip of velvet (Qwen3-TTS, its own image): her current ten-second sample is one sentence
with one comma, so Qwen has little of her pausing and phrase endings to copy. Qwen's Base model reads short passages
written for this (several sentences, commas, endings that settle, one quiet line of dialogue) as a copy of her sample,
TAKES takes each; the user picks one by ear and it becomes her base clip (the old sample moves to extra/, where its
speaker embedding still steadies her).

    python -m balaur.velvet_clip --voice /work/narrators/sultry-velvet --out /work/velvet-clips/calm

  velvet-clips/calm/<passage>-<take>.wav + .txt    each take and its words
  velvet-clips/calm/summary.txt               length, pace, the longest pause and the phrase-end fall (semitones;
                                              f12's natural endings fall about 3-4, a lift is above 0)

A livelier set (the user, 2026-12-23: "a tad monotone"; "a sample with plenty of variance, a slightly livelier tone"):

    python -m balaur.velvet_clip --set lively --voice /voice --out /work/velvet-clips/lively

  lively-<passage>-<take>   her current sample copied on passages written to move (a question, a laugh, a gasp, a
                            hush, short lines beside long ones) - her voice for sure, the text brings the life
  design-<passage>-<take>   VoiceDesign asked for her with a slightly livelier delivery, read directly - livelier
                            still, but the design may drift from her, so the summary gives each take's likeness to
                            her current sample (1.00 = the same voice; below about 0.85 she is someone else)
  summary-lively.txt        as above, plus the pitch range (semitones between her low and high notes; more = livelier)
"""

import argparse
import os

import numpy as np

from balaur import listening, phrase_end

BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
LANGUAGE = "English"
TAKES = 2
SEED = 4321
# About 18-22 s each, written for this (no one else's text)
PASSAGES = {
    "lantern": (
        "The lantern had nearly burned out. She sat a while longer anyway, listening to the rain against the "
        "shutters, and let the last of the warmth settle over her. Tomorrow could wait. For tonight, the house was "
        "quiet, and that was enough."),
    "letter": (
        "She read the letter twice, then folded it along its old creases and set it on the table. Outside, the "
        "garden had gone silver in the moonlight. Somewhere past the wall, a horse shifted in its stall, and then "
        "everything was still again."),
    "road": (
        "The road wound down through the pines, narrow and dark, and she took it slowly. Halfway down she stopped "
        "to look back at the castle, its windows lit one by one. Then she pulled her cloak a little closer, and "
        "went on."),
    "return": (
        "\u201cYou came back,\u201d he said quietly. She only nodded. There was so much she meant to tell him, the "
        "long months away, the cold, the waiting, but none of it seemed to matter now. She stepped inside, and "
        "closed the door behind her."),
}


# Written for the livelier set (no one else's text): each moves - a question, a laugh, a gasp, a hush
LIVELY = {
    "candles": (
        "Oh, she had not expected that. The door swung open on a room full of candles, hundreds of them, and every "
        "one was lit. Who would do such a thing? She laughed under her breath, half delighted, half afraid, and "
        "stepped inside before she could change her mind."),
    "market": (
        "The market was loud, and bright, and wonderful. Someone was selling oranges, someone else was arguing about "
        "the price of a goat, and a little boy ran past with a stolen pie. She caught his eye, grinned, and said "
        "nothing at all. Some secrets were worth keeping."),
    "dare": (
        "\u201cYou wouldn\u2019t dare,\u201d she said, smiling. He raised an eyebrow, and for one long moment neither "
        "of them moved. Then he did dare, of course he did, and the cold water hit her square in the face. She gasped, "
        "sputtered, and then, despite herself, she laughed."),
    "storm": (
        "The storm broke just after midnight. Thunder rolled over the hills, the shutters rattled, and the candles "
        "guttered all at once. She should have been frightened. Instead, she pressed her hands to the glass and "
        "watched the sky split open, wide awake, and thrilled."),
}
DESIGN = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
# velvet's own description (narrator.py) with a slightly livelier delivery
LIVELY_VOICE = (
    "A woman in her thirties with a low, velvety, sultry voice and a neutral American accent, reading a romance novel "
    "aloud at a natural audiobook pace with a slightly livelier, expressive delivery: her pitch rises and falls "
    "naturally with the meaning, a hint of a smile in her voice; a full, rich, resonant tone, clear and smooth, warm, "
    "a clean studio recording with soft, barely audible breaths between phrases, never theatrical.")


def pitch_range(audio: np.ndarray, rate: int) -> float:
    """Semitones between her low (10th percentile) and high (90th) voiced pitch: how much the reading moves."""
    f0 = phrase_end.pitch(audio / (np.abs(audio).max() + 1e-9), rate)
    f0 = f0[np.isfinite(f0)]
    if len(f0) < 20:
        return 0.0
    lo, hi = np.percentile(f0, [10, 90])
    return float(12 * np.log2(hi / lo))


def likeness(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def summary(name: str, text: str, audio: np.ndarray, rate: int) -> str:
    ends = phrase_end.phrase_ends(audio, rate)
    gaps = [(e - s) * phrase_end.HOP_S for s, e in phrase_end.pauses(audio / (np.abs(audio).max() + 1e-9), rate)]
    words = len(listening.WORD.findall(text))
    seconds = len(audio) / rate
    fall = f"{np.median(ends):+.1f}" if ends else "n/a"
    return (f"{name}: {seconds:.1f} s, {words / seconds * 60:.0f} wpm, longest pause {max(gaps, default=0):.2f} s, "
            f"phrase ends {fall} semitones")


def main() -> None:
    import soundfile as sf
    import torch

    from balaur.qwen_test import _load

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", default="/work/narrators/sultry-velvet", help="folder with voice.wav and voice.txt")
    ap.add_argument("--out", default="/work/velvet-clips/calm")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--set", choices=["calm", "lively"], default="calm")
    args = ap.parse_args()
    if args.set == "lively":
        return lively(args)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.voice, "voice.txt"), encoding="utf-8") as fh:
        words = fh.read().strip()
    lines = []
    with torch.inference_mode():
        model = _load(BASE, args.device)
        prompt = model.create_voice_clone_prompt(ref_audio=os.path.join(args.voice, "voice.wav"), ref_text=words)
        for name, text in PASSAGES.items():
            for take in range(1, TAKES + 1):
                stem = os.path.join(args.out, f"{name}-{take}")
                if os.path.exists(stem + ".wav"):
                    audio, rate = sf.read(stem + ".wav", dtype="float32")
                else:
                    torch.manual_seed(SEED + 100 * take + len(lines))
                    wavs, rate = model.generate_voice_clone(text=text, language=LANGUAGE, voice_clone_prompt=prompt)
                    audio = listening.trim(np.asarray(wavs[0], dtype=np.float32).squeeze(), rate)
                    sf.write(stem + ".wav", audio, rate)
                    with open(stem + ".txt", "w", encoding="utf-8") as fh:
                        fh.write(text + "\n")
                lines.append(summary(f"{name}-{take}", text, audio, rate))
                print(lines[-1], flush=True)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Done - listen in {args.out} and pick one", flush=True)


def lively(args) -> None:
    import soundfile as sf
    import torch

    from balaur.qwen_test import _load, _release

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.voice, "voice.txt"), encoding="utf-8") as fh:
        words = fh.read().strip()
    takes = {}  # name -> (text, audio, rate)

    def keep(name, text, wav, rate):
        audio = listening.trim(np.asarray(wav, dtype=np.float32).squeeze(), rate)
        sf.write(os.path.join(args.out, name + ".wav"), audio, rate)
        with open(os.path.join(args.out, name + ".txt"), "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        takes[name] = (text, audio, rate)

    def done(name, text):
        stem = os.path.join(args.out, name)
        if not os.path.exists(stem + ".wav"):
            return False
        audio, rate = sf.read(stem + ".wav", dtype="float32")
        takes[name] = (text, audio, rate)
        return True

    with torch.inference_mode():
        model = _load(DESIGN, args.device)
        for n, (passage, text) in enumerate(LIVELY.items()):
            for take in range(1, TAKES + 1):
                name = f"design-{passage}-{take}"
                if not done(name, text):
                    torch.manual_seed(SEED + 100 * take + n)
                    wavs, rate = model.generate_voice_design(text=text, instruct=LIVELY_VOICE, language=LANGUAGE)
                    keep(name, text, wavs[0], rate)
                print(f"{name} read", flush=True)
        del model
        _release()
        model = _load(BASE, args.device)
        sample = os.path.join(args.voice, "voice.wav")
        prompt = model.create_voice_clone_prompt(ref_audio=sample, ref_text=words)
        for n, (passage, text) in enumerate(LIVELY.items()):
            for take in range(1, TAKES + 1):
                name = f"lively-{passage}-{take}"
                if not done(name, text):
                    torch.manual_seed(SEED + 100 * take + n)
                    wavs, rate = model.generate_voice_clone(text=text, language=LANGUAGE, voice_clone_prompt=prompt)
                    keep(name, text, wavs[0], rate)
                print(f"{name} read", flush=True)
        her = model.create_voice_clone_prompt(ref_audio=sample, x_vector_only_mode=True)[0].ref_spk_embedding
        lines = []
        for name, (text, audio, rate) in sorted(takes.items()):
            other = model.create_voice_clone_prompt(ref_audio=(audio, rate), x_vector_only_mode=True)[0].ref_spk_embedding
            alike = likeness(her.float().cpu().numpy(), other.float().cpu().numpy())
            lines.append(f"{summary(name, text, audio, rate)}, pitch range {pitch_range(audio, rate):.1f} semitones, "
                         f"likeness {alike:.2f}")
            print(lines[-1], flush=True)
    calm = os.path.join(args.voice, "voice.wav")
    audio, rate = sf.read(calm, dtype="float32")
    lines.append(f"(her current sample: pitch range {pitch_range(audio, rate):.1f} semitones)")
    with open(os.path.join(args.out, "summary-lively.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Done - listen to the lively-* and design-* takes in {args.out} and pick one", flush=True)


if __name__ == "__main__":
    main()
