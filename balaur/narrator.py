"""Narrator candidates (Qwen3-TTS VoiceDesign, its own image balaur/qwen.Dockerfile): voices made from a description
alone – no real person's voice, so one of them can become the sellable narrator. Each candidate gets a reference clip
(voice.wav + voice.txt, what StyleTTS 2 takes as the voice), designed once; Qwen's clone model then reads the scene and
the first passage as a copy of that clip, so the voice stays the same throughout and the user can pick by ear. The StyleTTS listening test then reads with every candidate too (6-styletts-<model>-<candidate>).

    python -m balaur.narrator --out /work/narrators

  narrators/<candidate>/voice.wav     the reference clip (about ten seconds)
  narrators/<candidate>/scene.wav …   the candidate reading the listening texts

A file already there is kept (delete a candidate's folder to design it again; a new seed gives another take).
"""

import argparse
import os
import re

import numpy as np

from balaur import listening
from balaur.qwen_test import BASE, DESIGN, LANGUAGE, SEED, _load, _read, _release, missing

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
# Quotes and the narration around them are read as separate pieces: read whole, the narration took on the tone of
# the dialogue it framed (the user, 2026-12-22). A quote keeps its marks; narration in between stands alone.
# e.g. 'She smiled. “Come in,” she said, “quickly.”' -> She smiled. | “Come in,” | she said, | “quickly.”
# regex101: https://regex101.com/?regex=%28%E2%80%9C%5B%5E%E2%80%9D%5D%2A%E2%80%9D%7C%22%5B%5E%22%5D%2A%22%29&testString=She%20smiled.%20%E2%80%9CCome%20in%2C%E2%80%9D%20she%20said%2C%20%E2%80%9Cquickly.%E2%80%9D&flavor=python
QUOTE = re.compile(r'(“[^”]*”|"[^"]*")')
# Between a quote and its narration: a short breath, not a paragraph's pause
PIECE_GAP_S = 0.12
# The listening texts each candidate reads: the scene and the first passage (enough to choose by)
READINGS = 2


def pieces(paragraph: str) -> list:
    """A paragraph split into its quotes and the narration between them, in order, empty bits dropped."""
    return [p.strip() for p in QUOTE.split(paragraph) if p.strip(" ,")]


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
    found = candidates(args.out)
    with torch.inference_mode():
        # 1. The voice is designed once, from the description: each candidate's clip. (Designing again for every
        #    paragraph made a new woman each time – the scene jumped in pitch and a passage climbed, the user heard.)
        unmade = [(n, folder, text) for n, folder, text in found if not os.path.exists(os.path.join(folder, "voice.wav"))]
        if unmade:
            model = _load(DESIGN, args.device)
            for name, folder, text in unmade:
                os.makedirs(folder, exist_ok=True)
                torch.manual_seed(SEED)
                wavs, rate = model.generate_voice_design(text=REFERENCE_LINE, instruct=text, language=LANGUAGE)
                sf.write(os.path.join(folder, "voice.wav"),
                         listening.trim(np.asarray(wavs[0], dtype=np.float32).squeeze(), rate), rate)
                with open(os.path.join(folder, "voice.txt"), "w") as fh:
                    fh.write(REFERENCE_LINE + "\n")
                with open(os.path.join(folder, "description.txt"), "w") as fh:
                    fh.write(text + "\n")
                print(f"Designed: {name}", flush=True)
            del model
            _release()
        # 2. The readings copy that clip (Qwen's clone model), so every paragraph is the same voice as the clip
        todo = [(n, folder) for n, folder, _ in found if missing(args.out, n, names)]
        if todo:
            model = _load(BASE, args.device)
            for name, folder in todo:
                with open(os.path.join(folder, "voice.txt")) as fh:
                    words = fh.read().strip()
                prompt = model.create_voice_clone_prompt(ref_audio=os.path.join(folder, "voice.wav"), ref_text=words)

                def clone(text: str, prompt=prompt):
                    parts, rate = [], 0
                    for piece in pieces(text):
                        wavs, rate = model.generate_voice_clone(text=piece, language=LANGUAGE, voice_clone_prompt=prompt)
                        parts.append(listening.trim(np.asarray(wavs[0], dtype=np.float32).squeeze(), rate))
                    gap = np.zeros(int(rate * PIECE_GAP_S), dtype=np.float32)
                    return np.concatenate([x for part in parts for x in (part, gap)][:-1]), rate

                _read(args.out, name, readings, clone)
            del model
            _release()
    # Every candidate, the ones made before included
    summary = [line for name, _, _ in candidates(args.out) for line in _read(args.out, name, readings, None)]
    with open(os.path.join(args.out, "summary.txt"), "w") as fh:
        fh.write("\n".join(summary) + "\n")
    print("\n".join(summary), flush=True)
    print(f"Done - listen in {args.out}", flush=True)


if __name__ == "__main__":
    main()
