"""Full-length base samples of velvet in lantern-2's manner (the user, 2026-12-24: "like lantern 2, but the full
length a sample should be"). lantern-2 is 15 s; Qwen copies a voice best from about 20-25 s of calm, clean reading
with a few pauses, a quiet line of dialogue and a question, so each passage here is written for about 22 s.

    python -m balaur.velvet_samples --original /work/narrators/sultry-velvet --lantern /voice --out /work/velvet-samples

Two sources, TAKES takes each:
  orig-<passage>-<take>   read from her original design sample, the way lantern-2 itself was made
  copy-<passage>-<take>   read from lantern-2 (her current sample): closest to it, but a copy of a copy
  summary.txt             length, pace, the longest pause, phrase ends, pitch range, and likeness to lantern-2
                          (1.00 = the same voice); lantern-2's own numbers last, to compare

Then -Stage velvet-pick -Name orig-lantern-1 (or any other) makes it her sample.
"""

import argparse
import os

import numpy as np

from balaur import listening
from balaur.velvet_clip import BASE, LANGUAGE, likeness, pitch_range, summary

TAKES = 2
SEED = 8642
# A take slower than this ran on past its text (copy-hearth-1 once ran to 11 minutes): read again, up to RETRIES times
MIN_WPM = 110
RETRIES = 3
# Written for this (no one else's text); about 60-65 words each, about 22 s at her pace
PASSAGES = {
    "lantern": (
        "The lantern had nearly burned out. She sat a while longer anyway, listening to the rain against the "
        "shutters, and let the last of the warmth settle over her. Somewhere below, the old house creaked and sighed, "
        "the way it always did when the wind came up from the river. Tomorrow could wait. For tonight, the house was "
        "quiet, and that was enough."),
    "hearth": (
        "He found her by the fire, a book open in her lap, though she hadn\u2019t turned a page in an hour. "
        "\u201cYou should sleep,\u201d he said softly. She smiled without looking up. \u201cIn a little while.\u201d "
        "Outside, the snow kept falling, soft and slow, covering the road and the garden and the gate, until the "
        "whole world seemed to hold its breath."),
    "shore": (
        "The tide was coming in. She walked along the edge of it with her shoes in one hand, letting the cold water "
        "wash over her feet, and wondered when she had last felt this calm. Had it been years? It didn\u2019t matter "
        "now. The gulls had gone quiet, the sky was turning gold, and for once there was nowhere else she needed to "
        "be."),
}


def words_of(folder: str) -> str:
    with open(os.path.join(folder, "voice.txt"), encoding="utf-8") as fh:
        return fh.read().strip()


def main() -> None:
    import soundfile as sf
    import torch

    from balaur.qwen_test import _load

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", default="/work/narrators/sultry-velvet", help="her original design sample's folder")
    ap.add_argument("--lantern", default="/voice", help="lantern-2's folder (voice.wav, voice.txt)")
    ap.add_argument("--out", default="/work/velvet-samples")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sources = {"orig": args.original, "copy": args.lantern}
    lines = []
    with torch.inference_mode():
        model = _load(BASE, args.device)
        lantern_wav = os.path.join(args.lantern, "voice.wav")
        her = model.create_voice_clone_prompt(ref_audio=lantern_wav, x_vector_only_mode=True)[0].ref_spk_embedding
        her = her.float().cpu().numpy()
        for source, folder in sources.items():
            if not os.path.exists(os.path.join(folder, "voice.wav")):
                print(f"No sample in {folder} - the {source}-* takes are left out", flush=True)
                continue
            prompt = model.create_voice_clone_prompt(ref_audio=os.path.join(folder, "voice.wav"),
                                                     ref_text=words_of(folder))
            for n, (passage, text) in enumerate(PASSAGES.items()):
                for take in range(1, TAKES + 1):
                    name = f"{source}-{passage}-{take}"
                    stem = os.path.join(args.out, name)
                    if os.path.exists(stem + ".wav"):
                        audio, rate = sf.read(stem + ".wav", dtype="float32")
                    else:
                        for retry in range(RETRIES):
                            torch.manual_seed(SEED + 100 * take + n + 1000 * retry)
                            wavs, rate = model.generate_voice_clone(text=text, language=LANGUAGE,
                                                                    voice_clone_prompt=prompt)
                            audio = listening.trim(np.asarray(wavs[0], dtype=np.float32).squeeze(), rate)
                            if len(text.split()) / (len(audio) / rate) * 60 >= MIN_WPM:
                                break
                            print(f"{name} ran on past its text - read again", flush=True)
                        sf.write(stem + ".wav", audio, rate)
                        with open(stem + ".txt", "w", encoding="utf-8") as fh:
                            fh.write(text + "\n")
                    other = model.create_voice_clone_prompt(ref_audio=(audio, rate), x_vector_only_mode=True)
                    alike = likeness(her, other[0].ref_spk_embedding.float().cpu().numpy())
                    lines.append(f"{summary(name, text, audio, rate)}, pitch range {pitch_range(audio, rate):.1f} "
                                 f"semitones, likeness {alike:.2f}")
                    print(lines[-1], flush=True)
        audio, rate = sf.read(lantern_wav, dtype="float32")
        audio = audio if audio.ndim == 1 else audio.mean(axis=1)
        lines.append(f"(lantern-2 itself) {summary('lantern-2', words_of(args.lantern), audio, rate)}, "
                     f"pitch range {pitch_range(audio, rate):.1f} semitones")
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Done - listen in {args.out} and pick one", flush=True)


if __name__ == "__main__":
    main()
