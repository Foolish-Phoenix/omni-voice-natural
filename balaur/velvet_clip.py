"""Candidates for a longer base clip of velvet (Qwen3-TTS, its own image): her current ten-second sample is one sentence
with one comma, so Qwen has little of her pausing and phrase endings to copy. Qwen's Base model reads short passages
written for this (several sentences, commas, endings that settle, one quiet line of dialogue) as a copy of her sample,
TAKES takes each; the user picks one by ear and it becomes her base clip (the old sample moves to extra/, where its
speaker embedding still steadies her).

    python -m balaur.velvet_clip --voice /work/narrators/sultry-velvet --out /work/velvet-clips

  velvet-clips/<passage>-<take>.wav + .txt    each take and its words
  velvet-clips/summary.txt                    length, pace, the longest pause and the phrase-end fall (semitones;
                                              f12's natural endings fall about 3-4, a lift is above 0)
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
    ap.add_argument("--out", default="/work/velvet-clips")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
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


if __name__ == "__main__":
    main()
