"""StyleTTS 2 listening test (its own image, balaur/styletts.Dockerfile): the untrained LibriTTS model reads the same
texts as Lyra and Qwen, into the same folder (E:\\Balaur\\lyra-training\\qwen-test), so all of them can be heard side by
side before any training – and again after it (--checkpoint; <model> in the folder names is base or the checkpoint).

    python -m balaur.styletts_test --out /work/qwen-test

  4-styletts-<model>-<bank id>   a voice-bank reader's clip (LibriTTS-R readers – the model has heard them)
  5-styletts-<model>-designed    Qwen's designed voice (designed-voice.wav, made by the Qwen stage; skipped if it is not there)
                         – no real person's voice, the kind a sellable narrator would be
  6-styletts-<model>-<candidate> each narrator candidate (narrators/<candidate>/voice.wav, made by the narrator stage)

Files are named like the others (scene.wav, passage-1.wav …); summary-styletts-<model>.txt gives length and words per
minute. A file already there is kept (delete one to read it again).
"""

import argparse
import os

import numpy as np

from balaur import listening

# The bank voices the user found natural in the character test (2026-12-21)
BANK_VOICES = ("f12", "m07")
# m07 takes his brisk clip's pace and pauses less than f12 (the user, 2026-12-22): he is read once more with the
# pauses at punctuation stretched, as its own folder (…-m07-pauses140), to hear the difference
PAUSE_TRIALS = {"m07": 1.4}
SEED = 1234


def label_of(checkpoint: str, step: int = 0) -> str:
    """base for the LibriTTS model, else the checkpoint's name (epoch_2nd_00001, polish_02000); the running training's
    step_latest.pth is named by its step (step-01500), so a later check does not keep the earlier readings."""
    if not checkpoint:
        return "base"
    from balaur.styletts import run_prefix

    name = os.path.splitext(os.path.basename(checkpoint))[0]
    prefix = run_prefix(os.path.dirname(checkpoint))
    return f"{prefix}step-{step:05d}" if name == "step_latest" and step else prefix + name


def saved_step(checkpoint: str) -> int:
    """The step a running training's checkpoint was saved at (0 for anything else)."""
    if os.path.basename(checkpoint) != "step_latest.pth":
        return 0
    import torch

    from balaur import styletts

    with styletts._trusted_load():
        return int(torch.load(checkpoint, map_location="cpu").get("iters", 0))


def variants(out: str, work: str, label: str = "base", bank: tuple = BANK_VOICES) -> list:
    """(folder, clip) for each voice whose clip is there."""
    found = [(f"4-styletts-{label}-{v}", os.path.join(work, "voicebank", "clips", f"{v}.wav")) for v in bank]
    found.append((f"5-styletts-{label}-designed", os.path.join(out, "designed-voice.wav")))
    narrators = os.path.join(work, "narrators")
    for candidate in sorted(os.listdir(narrators)) if os.path.isdir(narrators) else []:
        found.append((f"6-styletts-{label}-{candidate}", os.path.join(narrators, candidate, "voice.wav")))
    for voice, pause in PAUSE_TRIALS.items():
        found.append((f"4-styletts-{label}-{voice}-pauses{round(pause * 100)}",
                      os.path.join(work, "voicebank", "clips", f"{voice}.wav")))
    return [(name, clip) for name, clip in found if os.path.exists(clip)]


def pause_of(folder: str) -> float:
    """1.4 for a …-pauses140 folder, else 1.0."""
    tail = folder.rsplit("-pauses", 1)
    return int(tail[1]) / 100 if len(tail) == 2 and tail[1].isdigit() else 1.0


def main() -> None:
    import soundfile as sf
    import torch

    from balaur import styletts

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="/work/qwen-test")
    ap.add_argument("--work", default="/work")
    ap.add_argument("--device", default="cuda", help="cpu for a slow check without a graphics card")
    ap.add_argument("--checkpoint", default="", help="one of our trained models instead of the base")
    ap.add_argument("--only", default="", help="just this reading (passage-1), as the training's listening checks do")
    ap.add_argument("--remove-checkpoint", action="store_true", help="delete the checkpoint when done (a check's copy)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    readings = [r for r in listening.readings(args.work, here) if not args.only or r[0] == args.only]
    label = label_of(args.checkpoint, saved_step(args.checkpoint)) if args.checkpoint else "base"
    voices = variants(args.out, args.work, label)
    if not voices:
        raise SystemExit("No voice clips found (voicebank\\clips, qwen-test\\designed-voice.wav or narrators\\*\\voice.wav).")
    reader = styletts.Reader(checkpoint=args.checkpoint or None, device=args.device)
    summary = []
    for folder, clip in voices:
        os.makedirs(os.path.join(args.out, folder), exist_ok=True)
        ref = reader.style(clip)
        for name, paragraphs in readings:
            path = os.path.join(args.out, folder, f"{name}.wav")
            if os.path.exists(path):
                audio, rate = sf.read(path, dtype="float32")
            else:
                pieces = []
                for i, text in enumerate(paragraphs):
                    torch.manual_seed(SEED + i)
                    pieces.append(listening.trim(reader.read(text, ref, pause_of(folder)), styletts.RATE))
                audio, rate = listening.join(pieces, styletts.RATE), styletts.RATE
                sf.write(path, audio, rate)
                print(f"Read: {folder}/{name}", flush=True)
            summary.append(listening.summary_line(f"{folder}/{name}", paragraphs, np.asarray(audio), rate))
    with open(os.path.join(args.out, f"summary-styletts-{label}.txt"), "w") as fh:
        fh.write("\n".join(summary) + "\n")
    print("\n".join(summary), flush=True)
    print(f"Done - listen in {args.out}", flush=True)
    if args.remove_checkpoint:
        del reader
        os.remove(args.checkpoint)


if __name__ == "__main__":
    main()
