"""velvet does the voices (the user, 2026-12-24: quotes kept the narrator's inflection whoever spoke). Like a human
narrator, velvet reads each character in a manner of their own: a gruff old man lower and rougher, a young woman
brighter and quicker - still her voice.

    python -m balaur.velvet_cast --voice /voice --out /work/velvet-cast

1. Qwen's VoiceDesign reads a line in character for each CHARACTERS entry: velvet's own description, performing that
   kind of speaker (TAKES takes: takes/<id>-<take>.wav).
2. Qwen's Base reads a test line from each take with velvet's speaker embedding (who she is) in place of the take's
   own: takes/<id>-<take>-as-velvet.wav is how the books will sound, velvet doing that voice.
3. The first take of each becomes the bank's clip (clips/<id>.wav, .txt) and voicebank.json lists them for the
   server's cast, with "speaker": "velvet" so the reader keeps her identity for every bank voice.

Then -Stage velvet-cast-pick -Name m21-2 makes take 2 that character's clip, and -Stage qwen-server serves the bank.
"""

import argparse
import json
import os
import shutil

import numpy as np

from balaur import listening
from balaur.velvet_clip import BASE, DESIGN, LANGUAGE, likeness

TAKES = 2
SEED = 9753
MIN_WPM = 90        # a take slower than this ran on past its line: read again, up to RETRIES times
RETRIES = 3
# velvet herself (narrator.py's sultry-velvet), performing a character: the {who} and {how} change
PERFORMING = (
    "A woman in her thirties with a low, velvety voice and a neutral American accent, an audiobook narrator voicing "
    "a character in a novel: {who}. She shifts her own voice to suggest them - {how} - the way a skilled narrator "
    "does voices, natural and believable, never cartoonish; a clean studio recording.")
# The cast's kinds of speaker: id (m/f + two digits, the bank's ids; from 21, apart from the readers' bank m01-f15 that
# earlier books were cast from), gender, how the server's cast picker sees them,
# the performance, and a line in character written for this (about 10-12 s)
CHARACTERS = (
    ("m21", "male", "gruff older man, deep and slow", "a gruff, weathered older man",
     "lower and rougher, slower, with a gravelly edge and clipped words",
     "Not sure this is the right conversation to be having, girl. Some of us have been on that wall for twenty "
     "years, and I'll tell you this much: the quiet nights are the ones you watch."),
    ("m22", "male", "young man, quick and confident, a little cocky", "a confident young man, quick and teasing",
     "a touch lower and brighter, quicker, easy and playful, a grin in the words",
     "Oh, come on, you can't be serious. I've climbed higher walls than that with one hand. Just keep watch, and "
     "if anyone asks, you never saw me."),
    ("m23", "male", "cold noble man, measured and precise", "a cold, aristocratic man",
     "lower and cooler, measured and precise, every word placed, never raising his voice",
     "You will find, my lady, that patience is rewarded in this court. Impatience, on the other hand, is "
     "remembered. Do sit down."),
    ("m24", "male", "big warm man, hearty and loud", "a big, warm-hearted man, loud and hearty",
     "lower and fuller, warm and booming, with a laugh close behind the words",
     "Ha! Look who finally decided to show up! Sit, sit, there's stew left, and I won't hear a word about it. You "
     "look half starved."),
    ("f21", "female", "young woman, bright and quick", "a bright, quick young woman",
     "a little higher and lighter, quicker, eager, words tumbling over each other",
     "Wait, wait, you have to hear this! She actually said yes. I didn't think she would, I really didn't, but "
     "she said yes!"),
    ("f22", "female", "stern older woman, dry and clipped", "a stern older woman with a dry wit",
     "lower and drier, clipped and unhurried, a raised eyebrow in every word",
     "I have buried two husbands and a very ungrateful goat, young man. I assure you, nothing you say will "
     "surprise me. Go on."),
    ("f23", "female", "gentle woman, soft and kind", "a gentle, kind woman",
     "softer and a little lighter, warm and slow, soothing",
     "Shh, it's all right. You're safe now. Nobody is going to hurt you here, I promise. Just rest a while, and "
     "we'll talk in the morning."),
    ("f24", "female", "sharp young woman, sarcastic", "a sharp-tongued, sarcastic young woman",
     "a touch higher, crisp and quick, dry and amused, with an edge",
     "Oh, wonderful. Another plan that ends with us running. Truly, I don't know what we'd do without your "
     "genius. Lead the way."),
)
# What velvet reads in each character's manner for the as-velvet check (written for this)
TEST_LINE = ("I told you before, and I'll tell you again. Whatever is out there in the dark, it isn't waiting for "
             "us to be ready.")


def bank_entry(cid: str, gender: str, describe: str) -> dict:
    return {"id": cid, "gender": gender, "describe": describe, "notes": "velvet doing the voice"}


def main() -> None:
    import soundfile as sf
    import torch

    from balaur.qwen_test import _load, _release

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", default="/voice", help="velvet's sample folder (voice.wav, voice.txt)")
    ap.add_argument("--out", default="/work/velvet-cast")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    takes_dir, clips_dir = os.path.join(args.out, "takes"), os.path.join(args.out, "clips")
    os.makedirs(takes_dir, exist_ok=True)
    os.makedirs(clips_dir, exist_ok=True)
    with torch.inference_mode():
        model = _load(DESIGN, args.device)
        for n, (cid, _, _, who, how, line) in enumerate(CHARACTERS):
            for take in range(1, TAKES + 1):
                stem = os.path.join(takes_dir, f"{cid}-{take}")
                if os.path.exists(stem + ".wav"):
                    continue
                for retry in range(RETRIES):
                    torch.manual_seed(SEED + 100 * take + n + 1000 * retry)
                    wavs, rate = model.generate_voice_design(text=line, instruct=PERFORMING.format(who=who, how=how),
                                                             language=LANGUAGE)
                    audio = listening.trim(np.asarray(wavs[0], dtype=np.float32).squeeze(), rate)
                    if len(line.split()) / (len(audio) / rate) * 60 >= MIN_WPM:
                        break
                sf.write(stem + ".wav", audio, rate)
                with open(stem + ".txt", "w", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                print(f"{cid}-{take} designed", flush=True)
        del model
        _release()
        model = _load(BASE, args.device)
        her = model.create_voice_clone_prompt(ref_audio=os.path.join(args.voice, "voice.wav"),
                                              x_vector_only_mode=True)[0].ref_spk_embedding
        lines = []
        for n, (cid, _, describe, _, _, line) in enumerate(CHARACTERS):
            for take in range(1, TAKES + 1):
                stem = os.path.join(takes_dir, f"{cid}-{take}")
                prompt = model.create_voice_clone_prompt(ref_audio=stem + ".wav", ref_text=line)
                own = prompt[0].ref_spk_embedding
                prompt[0].ref_spk_embedding = her.to(own)
                if not os.path.exists(stem + "-as-velvet.wav"):
                    torch.manual_seed(SEED + n)
                    wavs, rate = model.generate_voice_clone(text=TEST_LINE, language=LANGUAGE, voice_clone_prompt=prompt)
                    audio = listening.trim(np.asarray(wavs[0], dtype=np.float32).squeeze(), rate)
                    sf.write(stem + "-as-velvet.wav", audio, rate)
                audio, rate = sf.read(stem + "-as-velvet.wav", dtype="float32")
                other = model.create_voice_clone_prompt(ref_audio=(audio, rate), x_vector_only_mode=True)
                alike = likeness(her.float().cpu().numpy(), other[0].ref_spk_embedding.float().cpu().numpy())
                lines.append(f"{cid}-{take} ({describe}): likeness to velvet {alike:.2f}")
                print(lines[-1], flush=True)
            for ext in (".wav", ".txt"):
                clip = os.path.join(clips_dir, cid + ext)
                if not os.path.exists(clip):
                    shutil.copyfile(os.path.join(takes_dir, f"{cid}-1{ext}"), clip)
    with open(os.path.join(args.out, "voicebank.json"), "w", encoding="utf-8") as fh:
        json.dump({"speaker": "velvet", "voices": [bank_entry(c, g, d) for c, g, d, *_ in CHARACTERS]}, fh, indent=2)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Done - listen to takes/*-as-velvet.wav in {args.out}", flush=True)


if __name__ == "__main__":
    main()
