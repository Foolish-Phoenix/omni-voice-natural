"""Narrator candidates (Qwen3-TTS VoiceDesign, its own image balaur/qwen.Dockerfile): voices made from a description
alone – no real person's voice, so one of them can become the sellable narrator. Each candidate gets a reference clip
(voice.wav + voice.txt, what StyleTTS 2 takes as the voice) and reads the scene and the first passage, so the user can
pick by ear. The StyleTTS listening test then reads with every candidate too (6-styletts-<model>-<candidate>).

    python -m balaur.narrator --out /work/narrators

  narrators/<candidate>/voice.wav     the reference clip (about ten seconds)
  narrators/<candidate>/scene.wav …   the candidate reading the listening texts

A file already there is kept (delete a candidate's folder to design it again; a new seed gives another take).
"""

import argparse
import os

import numpy as np

from balaur import listening
from balaur.qwen_test import DESIGN, LANGUAGE, SEED, _load, _read, missing

# The user wants a sultry book reader (2026-12-22): a woman, low and warm, unhurried, intimate – an audiobook voice,
# not a whisper and not theatrical
CANDIDATES = {
    # The user's notes (2026-12-22): the first round was too breathy; then all were a tad slow, and british's inhales
    # were too deep and sharp in the mic. So: sultry from a low, warm, full voice, a natural audiobook pace, and clean
    # recordings with quiet breaths – no air in the voice, no audible inhales, never theatrical
    "sultry-velvet": (
        "A woman in her thirties with a low, velvety, sultry voice and a neutral American accent, reading a romance "
        "novel aloud intimately at a natural audiobook pace; a full, rich, resonant tone, clear and smooth, warm, "
        "a clean studio recording with soft, barely audible breaths between phrases, never theatrical."),
    "sultry-smoky": (
        "A woman in her late thirties with a smoky, slightly husky, low alto voice and a neutral American accent, "
        "narrating an audiobook in a seductive, confident way at a natural pace; a firm, full chest voice with a rich "
        "clear tone, relaxed and warm, a clean studio recording with soft, barely audible breaths between phrases, never cheerful, never over-enunciated."),
    "sultry-honey": (
        "A woman in her early thirties with a warm, honeyed low voice and a gentle American accent, telling a story "
        "sensually at a natural, easy audiobook pace; a clear, rounded, full-voiced and resonant tone, warm and "
        "intimate, confident, a clean studio recording with soft, barely audible breaths between phrases, not theatrical."),
    "sultry-midnight": (
        "A woman in her forties with a deep, warm alto voice and a neutral American accent, like a late-night radio "
        "host reading a novel at a natural, flowing pace; low with a slight rasp, a full and grounded tone, intimate "
        "and assured, a clean studio recording with soft, barely audible breaths between phrases, never theatrical."),
    "sultry-silk": (
        "A woman in her late twenties with a silky, low, smooth voice and a neutral American accent, narrating a "
        "romance with quiet playfulness held back, at a natural audiobook pace; a clear, polished, resonant tone, "
        "close, a hint of a smile, a clean studio recording with soft, barely audible breaths between phrases, not bubbly, not theatrical."),
    "sultry-british": (
        "A woman in her thirties with a low, warm, velvety voice and a soft southern English accent, reading a "
        "romance novel aloud intimately at a natural audiobook pace; a rich, clear and composed tone, full-voiced "
        "and smooth, a clean studio recording with soft, barely audible breaths between phrases, no deep or sharp inhales, not theatrical."),
    "sultry-dark": (
        "A woman in her thirties with a dark, rich contralto voice and a neutral American accent, narrating a dark "
        "fantasy romance at a natural, steady audiobook pace; a firm, clear, full chest voice with a crisp, focused "
        "tone and a hint of danger, confident and controlled, a clean studio recording with soft, barely audible breaths between phrases, never theatrical."),
    "sultry-whiskey": (
        "A woman in her late thirties with a warm, husky, low voice and a light Southern American drawl, telling a "
        "story seductively at a natural, easygoing pace; a full, grounded, smoky tone, confident, a clean studio recording with soft, barely audible breaths between phrases, not "
        "theatrical."),
}
# What each candidate says for its clip (written for this): about ten seconds of plain narration
REFERENCE_LINE = ("The candles had burned low by the time she finally looked up, and the quiet between them felt "
                  "warmer than the fire.")
# The listening texts each candidate reads: the scene and the first passage (enough to choose by)
READINGS = 2


def candidates(out: str, chosen: dict = CANDIDATES) -> list:
    """(name, folder, description) for every candidate, in a fixed order."""
    return [(name, os.path.join(out, name), text) for name, text in sorted(chosen.items())]


def main() -> None:
    import soundfile as sf
    import torch

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="/work/narrators")
    ap.add_argument("--work", default="/work")
    ap.add_argument("--device", default="cuda:0", help="cpu for a slow check without a graphics card")
    ap.add_argument("--clips-only", action="store_true",
                    help="only each candidate's ten-second clip (quick on the CPU beside a training); readings later")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    readings = [] if args.clips_only else listening.readings(args.work, here)[:READINGS]
    names = [n for n, _ in readings]
    todo = [(n, folder, text) for n, folder, text in candidates(args.out)
            if missing(args.out, n, names) or not os.path.exists(os.path.join(folder, "voice.wav"))]
    if todo:
        with torch.inference_mode():
            model = _load(DESIGN, args.device)
            for name, folder, text in todo:
                os.makedirs(folder, exist_ok=True)

                def design(words: str, text=text):
                    wavs, rate = model.generate_voice_design(text=words, instruct=text, language=LANGUAGE)
                    return wavs[0], rate

                clip = os.path.join(folder, "voice.wav")
                if not os.path.exists(clip):
                    torch.manual_seed(SEED)
                    audio, rate = design(REFERENCE_LINE)
                    sf.write(clip, listening.trim(np.asarray(audio, dtype=np.float32).squeeze(), rate), rate)
                    with open(os.path.join(folder, "voice.txt"), "w") as fh:
                        fh.write(REFERENCE_LINE + "\n")
                    with open(os.path.join(folder, "description.txt"), "w") as fh:
                        fh.write(text + "\n")
                    print(f"Designed: {name}", flush=True)
                _read(args.out, name, readings, design)
    # Every candidate, the ones made before included
    summary = [line for name, _, _ in candidates(args.out) for line in _read(args.out, name, readings, None)]
    with open(os.path.join(args.out, "summary.txt"), "w") as fh:
        fh.write("\n".join(summary) + "\n")
    print("\n".join(summary), flush=True)
    print(f"Done - listen in {args.out}", flush=True)


if __name__ == "__main__":
    main()
