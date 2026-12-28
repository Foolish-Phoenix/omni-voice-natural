"""velvet does the voices (the user, 2026-12-24: quotes kept the narrator's inflection whoever spoke). Like a human
narrator, velvet reads each character in a manner of their own - still her voice, unless the user picks a character's
own designed voice.

    python -m balaur.velvet_cast --voice /voice --out /work/velvet-cast

Lines run about 15-20 s (a sample wants about 15 s, like lantern-2).

1. Qwen's VoiceDesign reads a line in character for each CHARACTERS entry (takes/<id>-<take>.wav, round 2 in takes-2). Round 1 (takes
   1-2) performed them; the user found most of those cartoonish or flat, so round 2 (takes 3-5, for the characters
   in REDO) only hints at the character, with natural inflection.
2. Qwen's Base reads a test line from each take with velvet's speaker embedding in place of the take's own:
   <id>-<take>-as-velvet.wav beside each take, velvet doing that voice.
3. The takes the user kept from round 1 (LONG) are read again in the long line, in the same voice: takes-2/<id>-<take>-long.
4. characters.json lists every character for the pick stage. voicebank.json, the server's cast, lists only the
   voices the user picked (-Stage velvet-cast-pick -Name m22-1, with -Own for the designed voice itself), with
   "speaker": "velvet" so the reader keeps her identity for every voice not marked "own". A character with no pick is
   read by velvet as narrator.
"""

import argparse
import json
import os

import numpy as np

from balaur import listening
from balaur.velvet_clip import BASE, DESIGN, LANGUAGE, likeness, pitch_range

SEED = 9753
MIN_WPM = 90        # a take slower than this ran on past its line: read again, up to RETRIES times
RETRIES = 3
# Round 1: velvet herself (narrator.py's sultry-velvet), performing a character
PERFORMING = (
    "A woman in her thirties with a low, velvety voice and a neutral American accent, an audiobook narrator voicing "
    "a character in a novel: {who}. She shifts her own voice to suggest them - {how} - the way a skilled narrator "
    "does voices, natural and believable, never cartoonish; a clean studio recording.")
# Round 2 (the user: round 1's were cartoonish or overdone, and robotic or flat): only a hint of the character, and
# the line said the way a real person would say it
HINTING = (
    "A woman in her thirties with a low, velvety voice and a neutral American accent, an audiobook narrator reading a "
    "line of dialogue spoken by {who}. She only hints at the character with a slight, natural shift - {how} - and "
    "otherwise says the line the way a real person would, with natural, varied inflection that follows the meaning; "
    "understated and conversational, never acted, never cartoonish, never flat; a clean studio recording.")
ROUNDS = ((PERFORMING, (1, 2)), (HINTING, (3, 4, 5)))
# Each round's takes in a folder of its own (the user: the new ones in takes-2); the long versions go with round 2
FOLDERS = {PERFORMING: "takes", HINTING: "takes-2"}
LONG_FOLDER = "takes-2"
# The cast's kinds of speaker: id (m/f + two digits, the bank's ids; from 21, apart from the readers' bank m01-f15 that
# earlier books were cast from), gender, how the server's cast picker sees them, who they are, round 1's performance,
# round 2's hint, and a line in character written for this: about 55 words, 15-20 s (the user, 2026-12-24: a sample
# wants about 15 s, like lantern-2; Qwen copies a manner best from 15-25 s - round 1's lines were 10-12 s)
CHARACTERS = (
    ("m21", "male", "gruff older man, deep and slow", "a gruff, weathered older man",
     "lower and rougher, slower, with a gravelly edge and clipped words",
     "a little lower and slower, a touch of gravel",
     "Not sure this is the right conversation to be having, girl. Some of us have been on that wall for twenty "
     "years, and I'll tell you this much: the quiet nights are the ones you watch. The loud ones, you hear coming. "
     "It's the quiet that gets good men killed. So keep your eyes open, and your mouth shut."),
    ("m22", "male", "young man, quick and confident, a little cocky", "a confident young man, quick and teasing",
     "a touch lower and brighter, quicker, easy and playful, a grin in the words",
     "a touch quicker, a grin in the words",
     "Oh, come on, you can't be serious. I've climbed higher walls than that with one hand, in the rain, with a "
     "guard asleep at the top. Just keep watch, and if anyone asks, you never saw me. And if I'm not back by "
     "midnight, well, tell them I died bravely. Or handsomely. Either works."),
    ("m23", "male", "cold noble man, measured and precise", "a cold, aristocratic man",
     "lower and cooler, measured and precise, every word placed, never raising his voice",
     "a little cooler and more measured",
     "You will find, my lady, that patience is rewarded in this court. Impatience, on the other hand, is "
     "remembered. I have watched cleverer people than you lose everything for want of a single quiet hour. So you "
     "will wait, as everyone waits, and you will smile while you do it. Do sit down."),
    ("m24", "male", "big warm man, hearty and loud", "a big, warm-hearted man, loud and hearty",
     "lower and fuller, warm and booming, with a laugh close behind the words",
     "a little fuller and warmer, a laugh close by",
     "Ha! Look who finally decided to show up! Sit, sit, there's stew left, and I won't hear a word about it. You "
     "look half starved, the pair of you. When did you last eat something that wasn't out of a saddlebag? Eat "
     "first, talk later. Whatever trouble you've brought can wait for a full belly."),
    ("f21", "female", "young woman, bright and quick", "a bright, quick young woman",
     "a little higher and lighter, quicker, eager, words tumbling over each other",
     "a touch lighter and quicker",
     "Wait, wait, you have to hear this! She actually said yes. I didn't think she would, I really didn't, not "
     "after last time, but she looked right at him and said yes! Everyone just stopped. Even the musicians "
     "stopped. I've never seen anything like it. Come on, hurry, you'll miss the whole thing!"),
    ("f22", "female", "stern older woman, dry and clipped", "a stern older woman with a dry wit",
     "lower and drier, clipped and unhurried, a raised eyebrow in every word",
     "a little drier and more clipped",
     "I have buried two husbands and a very ungrateful goat, young man. I assure you, nothing you say will "
     "surprise me. I have heard every excuse there is, most of them twice, and a few of them from the goat. So "
     "sit up straight, stop fidgeting, and tell me what you've done. Go on. I'm waiting."),
    ("f23", "female", "gentle woman, soft and kind", "a gentle, kind woman",
     "softer and a little lighter, warm and slow, soothing",
     "a little softer and warmer",
     "Shh, it's all right. You're safe now. Nobody is going to hurt you here, I promise. The door is locked, the "
     "fire is warm, and I'm not going anywhere. Just rest a while, and shut your eyes if you can. Whatever "
     "happened out there can wait until morning, and we'll talk then. Sleep now."),
    ("f24", "female", "sharp young woman, sarcastic", "a sharp-tongued, sarcastic young woman",
     "a touch higher, crisp and quick, dry and amused, with an edge",
     "a little crisper, with dry amusement",
     "Oh, wonderful. Another plan that ends with us running. Truly, I don't know what we'd do without your "
     "genius. Last time it was the bridge, the time before that the swamp, and I still can't get the smell out "
     "of my boots. But please, lead the way. I'm sure this one will be different."),
)
# Round 2 is for the characters none of whose round-1 takes the user kept (2026-12-24: m22-1, m23-2, m24-1 kept)
REDO = ("m21", "f21", "f22", "f23", "f24")
# The takes the user kept from round 1 (2026-12-24), only 6-9 s: read again by Qwen's Base from that take in its
# long line, the same voice - its own designed voice (True, picked with -Own) or velvet doing it (False):
# takes-2/<id>-<take>-long.wav
LONG = {"m22": (1, False), "m23": (2, True), "m24": (1, True)}
# What velvet reads in each character's manner for the as-velvet check (written for this)
TEST_LINE = ("I told you before, and I'll tell you again. Whatever is out there in the dark, it isn't waiting for "
             "us to be ready.")


def takes_for(cid: str) -> list:
    """(direction, take numbers) of each round this character is designed in."""
    return [(text, takes) for text, takes in ROUNDS if text is PERFORMING or cid in REDO]


def direction(text: str, who: str, performance: str, hint: str) -> str:
    return text.format(who=who, how=performance if text is PERFORMING else hint)


def words_of(stem: str, fallback: str) -> str:
    """The words a take says (its .txt, written when it was made), else `fallback`."""
    try:
        with open(stem + ".txt", encoding="utf-8") as fh:
            return fh.read().strip() or fallback
    except OSError:
        return fallback


def characters_file(chars=CHARACTERS) -> dict:
    """What the pick stage needs about each character: gender and how the cast picker sees them."""
    return {"characters": [{"id": c, "gender": g, "describe": d} for c, g, d, *_ in chars]}


# The cast as the user chose it (2026-12-24, listening to the takes): m22-1-long is really good (velvet doing it), m23
# and m24 their own designed voices (round 1's picks, read long), f24 left out (velvet reads her); m21 and f21-f23 were
# passable - their best round-2 take is chosen by ear's proxy (auto_pick). -Stage velvet-cast-pick still overrides
# Since velvet's voice changed (velvet-10b-flow-42, 2026-12-28) every character keeps its own designed voice: her new
# speaker embedding in a character's prompt made "harsh and drastic changes to each character voice", some midway
# through a quote (the user, chapter 21 of Trailer Park Elves) - the take's clip and her embedding pull two ways
CHOSEN = {"m22": ("m22-1-long", True), "m23": ("m23-2-long", True), "m24": ("m24-1-long", True)}
AUTO = {"m21": (3, 4, 5), "f21": (3, 4, 5), "f22": (3, 4, 5), "f23": (3, 4, 5)}
RANGE_WEIGHT = 0.3      # a semitone more pitch range weighs as this many fewer flat long words a minute


def find_take(out: str, name: str) -> str:
    """The take's path without .wav, in takes-2 or takes (the user moved round 2 there by hand); "" if missing."""
    for folder in (LONG_FOLDER, FOLDERS[PERFORMING]):
        stem = os.path.join(out, folder, name)
        if os.path.exists(stem + ".wav"):
            return stem
    return ""


def flatness(audio: np.ndarray, rate: int) -> float:
    """Flat long words a minute, less RANGE_WEIGHT per semitone of pitch range: lower reads less robotic."""
    from balaur.qwen_server import flat_stretches

    return flat_stretches(audio, rate) / max(len(audio) / rate, 1e-6) * 60 - RANGE_WEIGHT * pitch_range(audio, rate)


def auto_pick(out: str) -> list:
    """The cast's voices as the user chose them, and the least flat round-2 take for the rest, copied to clips/ and
    written to voicebank.json; a bank the user picked by hand is left as it is. The picked names back."""
    import shutil

    bank = os.path.join(out, "voicebank.json")
    try:
        with open(bank, encoding="utf-8-sig") as fh:
            current = json.load(fh)
        if current.get("picked") and not current.get("auto"):
            return [v.get("take", v.get("id")) for v in current.get("voices", [])]
    except (OSError, ValueError, AttributeError):
        pass
    import soundfile as sf

    known = {c: (g, d) for c, g, d, *_ in CHARACTERS}
    picks = {}
    for cid, (name, own) in CHOSEN.items():
        if find_take(out, name):
            picks[cid] = (name, own)
    for cid, takes in AUTO.items():
        scored = []
        for take in takes:
            stem = find_take(out, f"{cid}-{take}")
            if stem and os.path.exists(stem + "-as-velvet.wav"):
                audio, rate = sf.read(stem + "-as-velvet.wav", dtype="float32")
                scored.append((flatness(audio if audio.ndim == 1 else audio.mean(axis=1), rate), f"{cid}-{take}"))
        if scored:
            picks[cid] = (min(scored)[1], True)
    os.makedirs(os.path.join(out, "clips"), exist_ok=True)
    voices = []
    for cid, (name, own) in picks.items():
        stem = find_take(out, name)
        for ext in (".wav", ".txt"):
            shutil.copyfile(stem + ext, os.path.join(out, "clips", cid + ext))
        gender, describe = known[cid]
        voices.append({"id": cid, "gender": gender, "describe": describe, "own": own, "take": name,
                       "notes": "its own voice" if own else "velvet doing the voice"})
    with open(bank, "w", encoding="utf-8") as fh:
        json.dump({"speaker": "velvet", "picked": True, "auto": True, "voices": voices}, fh, indent=2)
    return [v["take"] for v in voices]


def main() -> None:
    import soundfile as sf
    import torch

    from balaur.qwen_test import _load, _release

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", default="/voice", help="velvet's sample folder (voice.wav, voice.txt)")
    ap.add_argument("--out", default="/work/velvet-cast")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--pick-only", action="store_true", help="only choose the cast from the takes there (no card)")
    args = ap.parse_args()
    if args.pick_only:
        print("velvet's cast: " + (", ".join(auto_pick(args.out)) or "none - she reads everyone"), flush=True)
        return
    for folder in set(FOLDERS.values()) | {LONG_FOLDER}:
        os.makedirs(os.path.join(args.out, folder), exist_ok=True)
    os.makedirs(os.path.join(args.out, "clips"), exist_ok=True)
    with torch.inference_mode():
        model = _load(DESIGN, args.device)
        for n, (cid, _, _, who, performance, hint, line) in enumerate(CHARACTERS):
            for text, takes in takes_for(cid):
                for take in takes:
                    stem = os.path.join(args.out, FOLDERS[text], f"{cid}-{take}")
                    if os.path.exists(stem + ".wav"):
                        continue
                    for retry in range(RETRIES):
                        torch.manual_seed(SEED + 100 * take + n + 1000 * retry)
                        wavs, rate = model.generate_voice_design(
                            text=line, instruct=direction(text, who, performance, hint), language=LANGUAGE)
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
        for n, (cid, _, describe, _, _, _, line) in enumerate(CHARACTERS):
            for text, takes in takes_for(cid):
                for take in takes:
                    stem = os.path.join(args.out, FOLDERS[text], f"{cid}-{take}")
                    if not os.path.exists(stem + "-as-velvet.wav"):
                        prompt = model.create_voice_clone_prompt(ref_audio=stem + ".wav", ref_text=words_of(stem, line))
                        prompt[0].ref_spk_embedding = her.to(prompt[0].ref_spk_embedding)
                        torch.manual_seed(SEED + n)
                        wavs, rate = model.generate_voice_clone(text=TEST_LINE, language=LANGUAGE,
                                                                voice_clone_prompt=prompt)
                        audio = listening.trim(np.asarray(wavs[0], dtype=np.float32).squeeze(), rate)
                        sf.write(stem + "-as-velvet.wav", audio, rate)
                    audio, rate = sf.read(stem + "-as-velvet.wav", dtype="float32")
                    other = model.create_voice_clone_prompt(ref_audio=(audio, rate), x_vector_only_mode=True)
                    alike = likeness(her.float().cpu().numpy(), other[0].ref_spk_embedding.float().cpu().numpy())
                    lines.append(f"{cid}-{take} ({describe}): likeness to velvet {alike:.2f}")
                    print(lines[-1], flush=True)
        for n, (cid, _, _, _, _, _, line) in enumerate(CHARACTERS):
            if cid not in LONG:
                continue
            take, own = LONG[cid]
            stem = os.path.join(args.out, FOLDERS[PERFORMING], f"{cid}-{take}")
            out = os.path.join(args.out, LONG_FOLDER, f"{cid}-{take}-long")
            if os.path.exists(out + ".wav") or not os.path.exists(stem + ".wav"):
                continue
            prompt = model.create_voice_clone_prompt(ref_audio=stem + ".wav", ref_text=words_of(stem, line))
            if not own:
                prompt[0].ref_spk_embedding = her.to(prompt[0].ref_spk_embedding)
            for retry in range(RETRIES):
                torch.manual_seed(SEED + n + 1000 * retry)
                wavs, rate = model.generate_voice_clone(text=line, language=LANGUAGE, voice_clone_prompt=prompt)
                audio = listening.trim(np.asarray(wavs[0], dtype=np.float32).squeeze(), rate)
                if len(line.split()) / (len(audio) / rate) * 60 >= MIN_WPM:
                    break
            sf.write(out + ".wav", audio, rate)
            with open(out + ".txt", "w", encoding="utf-8") as fh:
                fh.write(line + "\n")
            print(f"{cid}-{take}-long read ({len(audio) / rate:.1f} s)", flush=True)
    with open(os.path.join(args.out, "characters.json"), "w", encoding="utf-8") as fh:
        json.dump(characters_file(), fh, indent=2)
    bank = os.path.join(args.out, "voicebank.json")
    try:
        with open(bank, encoding="utf-8-sig") as fh:
            picked = bool(json.load(fh).get("picked"))
    except (OSError, ValueError, AttributeError):
        picked = False
    if not picked:    # the user's picks are kept; before any (or round 1's every-take-1 bank) it is empty
        with open(bank, "w", encoding="utf-8") as fh:
            json.dump({"speaker": "velvet", "voices": []}, fh, indent=2)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Done - listen in {args.out}\\takes", flush=True)


if __name__ == "__main__":
    main()
