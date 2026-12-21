"""Qwen3-TTS listening test (its own image, balaur/qwen.Dockerfile): the same texts as Lyra's reading
(balaur.qwen_lyra), read by Qwen3-TTS 1.7B three ways, so the user can hear whether it is worth moving to – it is
Apache 2.0, so a voice built on it could be sold.

    python -m balaur.qwen_test --out /work/qwen-test

  1-qwen-clone           the Base model cloning Lyra's clip (lyra-clip.wav + its words) – Qwen's sound with her voice
                         (Lyra's clip is Expresso, non-commercial: this one is for listening only)
  2-qwen-designed        the VoiceDesign model reading from a description alone – a voice that is no real person
  3-qwen-designed-clone  the Base model cloning that designed voice – the same voice steady over a whole book, the
                         way a sellable narrator would be made

Each paragraph is read whole; files are named like Lyra's (scene.wav, passage-1.wav …); summary.txt gives length and
words per minute. A file already there is kept (delete one to read it again).
"""

import argparse
import os

import numpy as np

from balaur import listening

BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DESIGN = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
LANGUAGE = "English"
SEED = 1234
# The designed narrator: the user wants a natural speaking tone, not chipper or theatrical
DESCRIPTION = ("A woman in her thirties with a warm, natural, slightly low voice and a neutral American accent, "
               "reading an audiobook in a relaxed, conversational way at an easy pace; calm and grounded, "
               "not cheerful, not theatrical, never over-enunciated.")
# What the designed voice says for its clip (written for this test): about ten seconds of plain narration
REFERENCE_LINE = ("The house at the end of the lane had been empty for years, and nobody in town could quite say why. "
                  "Still, every evening, someone left the porch light on.")
VARIANTS = ("1-qwen-clone", "2-qwen-designed", "3-qwen-designed-clone")


def missing(out: str, variant: str, names: list) -> list:
    folder = os.path.join(out, variant)
    return [n for n in names if not os.path.exists(os.path.join(folder, f"{n}.wav"))]


def main() -> None:
    import torch

    with torch.inference_mode():
        _render()


def _load(name: str, device: str):
    import torch
    from qwen_tts import Qwen3TTSModel

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    return Qwen3TTSModel.from_pretrained(name, device_map=device, dtype=dtype)


def _release() -> None:
    """Gives a model's memory back once nothing holds it any more (the two models do not fit on 8 GB together)."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _read(out: str, variant: str, readings: list, speak) -> list:
    """Each reading not there yet, paragraph by paragraph through speak(text) -> (audio, rate); summary lines back."""
    import soundfile as sf
    import torch

    folder = os.path.join(out, variant)
    os.makedirs(folder, exist_ok=True)
    lines = []
    for name, paragraphs in readings:
        path = os.path.join(folder, f"{name}.wav")
        if os.path.exists(path):
            audio, rate = sf.read(path, dtype="float32")
        else:
            pieces, rate = [], 0
            for i, text in enumerate(paragraphs):
                torch.manual_seed(SEED + i)
                audio, rate = speak(text)
                pieces.append(listening.trim(np.asarray(audio, dtype=np.float32).squeeze(), rate))
            audio = listening.join(pieces, rate)
            sf.write(path, audio, rate)
            print(f"Read: {variant}/{name}", flush=True)
        lines.append(listening.summary_line(f"{variant}/{name}", paragraphs, audio, rate))
    return lines


def _designed(args, readings: list, names: list, designed: str) -> list:
    """The VoiceDesign model: the designed voice's clip, then 2-qwen-designed; the model is gone when this returns."""
    import soundfile as sf
    import torch

    if not missing(args.out, VARIANTS[1], names) and os.path.exists(designed):
        return _read(args.out, VARIANTS[1], readings, None)
    model = _load(DESIGN, args.device)

    def design(text: str):
        wavs, rate = model.generate_voice_design(text=text, instruct=DESCRIPTION, language=LANGUAGE)
        return wavs[0], rate

    if not os.path.exists(designed):
        torch.manual_seed(SEED)
        audio, rate = design(REFERENCE_LINE)
        sf.write(designed, listening.trim(np.asarray(audio, dtype=np.float32).squeeze(), rate), rate)
        print("The designed voice's clip is written", flush=True)
    return _read(args.out, VARIANTS[1], readings, design)


def _cloned(args, readings: list, names: list, voices: list) -> list:
    """The Base model cloning each (variant, clip, its words); the model is gone when this returns."""
    if not any(missing(args.out, v, names) for v, _, _ in voices):
        return [line for v, _, _ in voices for line in _read(args.out, v, readings, None)]
    model = _load(BASE, args.device)
    lines = []
    for variant, ref_audio, ref_text in voices:
        prompt = model.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text) \
            if missing(args.out, variant, names) else None

        def clone(text: str, prompt=prompt):
            wavs, rate = model.generate_voice_clone(text=text, language=LANGUAGE, voice_clone_prompt=prompt)
            return wavs[0], rate

        lines += _read(args.out, variant, readings, clone)
    return lines


def _render() -> None:
    import soundfile as sf

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="/work/qwen-test")
    ap.add_argument("--work", default="/work")
    ap.add_argument("--device", default="cuda:0", help="cpu for a slow check without a graphics card")
    ap.add_argument("--only", default="", help="read only the scene's first paragraph (a quick check)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    readings = listening.readings(args.work, here)
    if args.only:
        readings = [(n, p[:1]) for n, p in readings[:1]]
    names = [n for n, _ in readings]
    os.makedirs(args.out, exist_ok=True)
    clip = os.path.join(args.out, "lyra-clip.wav")
    if not os.path.exists(clip):
        raise SystemExit(f"No {clip} – Lyra's side (balaur.qwen_lyra) runs first.")
    with open(os.path.join(args.out, "lyra-clip.txt")) as fh:
        clip_text = fh.read().strip()
    designed = os.path.join(args.out, "designed-voice.wav")
    summary = []

    summary += _designed(args, readings, names, designed)
    _release()
    summary += _cloned(args, readings, names, [(VARIANTS[0], clip, clip_text), (VARIANTS[2], designed, REFERENCE_LINE)])
    _release()

    lyra = [f for f in sorted(os.listdir(args.out)) if f.startswith("0-") and os.path.isdir(os.path.join(args.out, f))]
    for folder in lyra:
        for name, paragraphs in readings:
            path = os.path.join(args.out, folder, f"{name}.wav")
            if os.path.exists(path):
                audio, rate = sf.read(path, dtype="float32")
                summary.insert(0, listening.summary_line(f"{folder}/{name}", paragraphs, audio, rate))
    with open(os.path.join(args.out, "summary.txt"), "w") as fh:
        fh.write("\n".join(summary) + "\n")
    print("\n".join(summary), flush=True)
    print(f"Done - listen in {args.out}", flush=True)


if __name__ == "__main__":
    main()
