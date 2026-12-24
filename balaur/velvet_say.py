"""How velvet should be told to say a word she says wrong (the user, 2026-12-24: "close" still comes out "clos",
like "clause", though the server and the reader spell it "clohss" and "cloze"). She reads a sentence with each
spelling, TAKES takes each, and the user picks by ear.

    python -m balaur.velvet_say --out /work/velvet-say

Files: <sense>-<spelling>-<take>.wav, e.g. near-klohs-1.wav ("close to the fire") and shut-kloze-2.wav ("close the
door"); <sense>-close-* is the word as written, to compare.
"""

import argparse
import os

import numpy as np

from balaur import listening
from balaur import qwen_server as qs

TAKES = 2
SEED = 4321
# Each sense of the word: a sentence written for this ({w} where the word goes) and the spellings to try
WORDS = {
    "near": ("She stood {w} to the fire, {w} enough to feel its warmth on her face.",
             ("close", "clohss", "klohs", "kloce", "cloase")),     # rhymes with "dose"
    "shut": ("{W} the door behind you, and {w} the shutters before the rain comes.",
             ("close", "cloze", "klohz", "kloze", "clohz")),       # rhymes with "nose"
}


def sentence(template: str, spelling: str) -> str:
    return template.format(w=spelling, W=spelling[0].upper() + spelling[1:])


def main() -> None:
    import soundfile as sf
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/work/velvet-say")
    ap.add_argument("--voice", default=qs.NARRATOR)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    qs.load_model()
    found = qs.voice(args.voice)
    if found is None:
        raise SystemExit(f"No voice {args.voice} in {qs.VOICES_DIR}")
    items, _ = found
    with torch.inference_mode():
        for sense, (template, spellings) in WORDS.items():
            for spelling in spellings:
                text = sentence(template, spelling)
                for take in range(1, TAKES + 1):
                    file = os.path.join(args.out, f"{sense}-{spelling}-{take}.wav")
                    if os.path.exists(file):
                        continue
                    torch.manual_seed(SEED + take)
                    wavs, rate = qs.state["model"].generate_voice_clone(text=[text], language=qs.LANGUAGE,
                                                                        voice_clone_prompt=items, **qs.SAMPLING)
                    audio = listening.trim(np.asarray(wavs[0], dtype=np.float32).squeeze(), rate)
                    sf.write(file, qs.quiet_clicks(audio, rate), rate)
                    print(f"{sense}-{spelling}-{take}: {text}", flush=True)
    print(f"Done - listen in {args.out} and tell Claude which spelling says each one right", flush=True)


if __name__ == "__main__":
    main()
