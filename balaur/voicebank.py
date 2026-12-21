"""Voice bank: a set of real readers' voices for audiobook characters, each described so Claude can cast
characters from the descriptions, with a sample line read by the books' model so the user can listen.

    python -m balaur.voicebank --model /work/merged/lyra-r3 --data /work/data --out /work/voicebank

Takes COUNT men and COUNT women from round 1's readers (balaur/selection/readers.tsv, LibriTTS-R, CC BY 4.0),
evenly spread from the deepest to the highest voice (leaving out pitches where men and women overlap),
each cloned from the reader's most typical clip (pitch movement nearest their usual) whose words Whisper hears
as written, with rumble below 80 Hz taken out, and writes:
  voicebank.json      id, gender, pitch, pace, a description, the user's notes, the clip and its words
  clips/<id>.wav/.txt the reader's recording the voice is cloned from
  prompts/<id>.pt     OmniVoice's voice prompt made from it
  samples/<id>.wav    the sample line in that voice
Notes the user wrote into voicebank.json are kept (by reader) when this runs again.
"""

import argparse
import csv
import json
import os
import re
import subprocess
from typing import Optional

COUNT = 15
GUIDANCE = 1.5            # the Balaur server's setting
DENOISE = False
SEED = 1234
PITCH_WORDS = ("very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch")
PACE_UNHURRIED = 150.0    # words per minute: below is unhurried, above PACE_BRISK brisk
PACE_BRISK = 170.0
GENDERS = {"m": "male", "f": "female"}
# men's and women's measured pitches overlap (highest man 165 Hz, lowest woman 166 Hz); a voice in between can
# sound like the other gender, so the bank keeps men up to MALE_MAX_HZ and women from FEMALE_MIN_HZ
MALE_MAX_HZ = 150.0
FEMALE_MIN_HZ = 180.0
CLIP_S = 9.0              # a voice's clip: among the CANDIDATES clips nearest this long, the most typical
CLIP_RANGE_S = (5.0, 14.0)
CANDIDATES = 12
DELIVERY_WORDS = ("flat delivery", "even delivery", "lively delivery")
PITCH_HZ = (60.0, 400.0)  # pitch search range for liveliness
PITCH_RATE = 16000
CLIP_FILTER = "highpass=f=80"  # rumble and mic pops out of a reader's clip: a cloned voice copies them
WHISPER = "small.en"
EDGE_WORDS = 2            # a clip's first and last words must be heard as written (a leftover word there is
MAX_WORD_DIFF = 1         # what the clone says before each line); the word counts may differ by this much
# a word: letters, digits, apostrophes. Example: "isn't" in "Isn't it 'fine'?"
WORD = re.compile(r"[a-z0-9']+")
SAMPLE = ('"Well, I never expected to see you here. But I suppose it can\'t be helped, '
          'so come in out of the rain and tell me everything."')


def spread(rows: list, available: set, gender: str, count: int) -> list:
    """count readers of one gender with clips on the PC, evenly spaced from the lowest to the highest pitch."""
    def clear(r: dict) -> bool:
        hz = float(r["pitch_hz"])
        return hz <= MALE_MAX_HZ if gender == "m" else hz >= FEMALE_MIN_HZ

    found = sorted((r for r in rows if r["gender"] == gender and r["speaker_id"] in available and clear(r)),
                   key=lambda r: float(r["pitch_hz"]))
    if len(found) <= count:
        return found
    if count == 1:
        return [found[len(found) // 2]]
    picks = sorted({round(i * (len(found) - 1) / (count - 1)) for i in range(count)})
    return [found[i] for i in picks]


def pitch_word(rank: int, total: int) -> str:
    """Where a voice sits among its gender, lowest first, in OmniVoice's pitch words."""
    return PITCH_WORDS[rank * len(PITCH_WORDS) // total]


def pace_word(wpm: float) -> str:
    if wpm < PACE_UNHURRIED:
        return "unhurried"
    return "even pace" if wpm <= PACE_BRISK else "brisk"


def delivery_word(rank: int, total: int) -> str:
    """Where a voice's liveliness sits among its gender, flattest first."""
    return DELIVERY_WORDS[rank * len(DELIVERY_WORDS) // total]


def liveliness(hz) -> float:
    """How far a clip's pitch moves: the spread of its voiced frames in semitones (pyin's NaN = unvoiced)."""
    import numpy as np

    voiced = hz[~np.isnan(hz)]
    if len(voiced) < 2:
        return 0.0
    return float(np.std(12 * np.log2(voiced / np.median(voiced))))


def candidates(lengths: dict, count: int = CANDIDATES) -> list:
    """The clips (id: seconds) within CLIP_RANGE_S nearest CLIP_S long, nearest first."""
    low, high = CLIP_RANGE_S
    return [u for _, u in sorted((abs(s - CLIP_S), u) for u, s in lengths.items() if low <= s <= high)][:count]


def by_typical(spreads: dict) -> list:
    """Clips (id: pitch movement) ordered from the reader's most typical (nearest their median) outwards."""
    if not spreads:
        return []
    middle = sorted(spreads.values())[len(spreads) // 2]
    return sorted(spreads, key=lambda u: abs(spreads[u] - middle))


def typical(spreads: dict) -> Optional[str]:
    """The clip whose pitch movement is nearest the reader's median: their natural speaking tone."""
    order = by_typical(spreads)
    return order[0] if order else None


def words(text: str) -> list:
    return [w.strip("'") for w in WORD.findall(text.lower()) if w.strip("'")]


def heard_right(text: str, heard: str) -> bool:
    """Whether Whisper heard a clip say its written words: same first and last words, nearly the same count."""
    said, heard_words = words(text), words(heard)
    return (len(heard_words) >= EDGE_WORDS and abs(len(said) - len(heard_words)) <= MAX_WORD_DIFF
            and said[:EDGE_WORDS] == heard_words[:EDGE_WORDS] and said[-EDGE_WORDS:] == heard_words[-EDGE_WORDS:])


def voice_id(gender: str, rank: int) -> str:
    return f"{gender}{rank + 1:02d}"


def entry(row: dict, rank: int, total: int, clip_uid: str, clip_text: str, clip_s: float,
          lively: float, delivery: str) -> dict:
    vid = voice_id(row["gender"], rank)
    gender, pitch, pace = GENDERS[row["gender"]], pitch_word(rank, total), pace_word(float(row["wpm"]))
    return {"id": vid, "gender": gender, "pitch": pitch, "pitch_hz": float(row["pitch_hz"]),
            "pace": pace, "wpm": float(row["wpm"]), "delivery": delivery, "liveliness": lively,
            "describe": f"{gender}, {pitch}, {pace}, {delivery}", "notes": "",
            "source": f"LibriTTS-R reader {row['speaker_id']} (CC BY 4.0)",
            "clip": f"clips/{vid}.wav", "clip_text": clip_text, "clip_s": clip_s}


def keep_notes(fresh: list, path: str) -> list:
    """The user's notes from an earlier voicebank.json, carried over by reader (ids can move on a rerun)."""
    if not os.path.exists(path):
        return fresh
    with open(path) as fh:
        notes = {v.get("source", v["id"]): v.get("notes", "") for v in json.load(fh).get("voices", [])}
    return [{**v, "notes": notes.get(v.get("source", v["id"]), v["notes"])} for v in fresh]


def _clips(wav_dir: str) -> dict:
    clips = {}
    for name in os.listdir(wav_dir):
        if name.endswith(".wav"):
            clips.setdefault(name.split("_")[0], []).append(name[:-len(".wav")])
    return clips


def _choose_clip(wav_dir: str, uids: list, whisper) -> Optional[tuple]:
    """(clip id, seconds, liveliness) of a reader's most typical clip near CLIP_S whose words Whisper hears as
    written, or None."""
    import librosa
    import soundfile as sf

    lengths = {u: sf.info(os.path.join(wav_dir, u + ".wav")).duration for u in uids}
    audio, spreads = {}, {}
    for uid in candidates(lengths):
        audio[uid], _ = librosa.load(os.path.join(wav_dir, uid + ".wav"), sr=PITCH_RATE)
        hz, _, _ = librosa.pyin(audio[uid], fmin=PITCH_HZ[0], fmax=PITCH_HZ[1], sr=PITCH_RATE)
        spreads[uid] = liveliness(hz)
    for uid in by_typical(spreads):
        with open(os.path.join(wav_dir, uid + ".txt")) as fh:
            text = fh.read()
        segments, _ = whisper.transcribe(audio[uid], language="en")
        if heard_right(text, " ".join(s.text for s in segments)):
            return uid, lengths[uid], round(spreads[uid], 2)
    return None


def _clean_clip(src: str, dst: str) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-af", CLIP_FILTER, dst], check=True)


def main() -> None:
    import torch

    with torch.inference_mode():
        _build()


def _build() -> None:
    import soundfile as sf
    import torch
    from faster_whisper import WhisperModel
    from omnivoice import OmniVoice
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="the books' merged model, e.g. /work/merged/lyra-r3")
    ap.add_argument("--data", default="/work/data", help="round 1's recordings (data/wav)")
    ap.add_argument("--out", default="/work/voicebank")
    ap.add_argument("--count", type=int, default=COUNT, help="voices per gender")
    ap.add_argument("--device", default="cuda:0", help="cpu for a slow check without a graphics card")
    args = ap.parse_args()

    wav_dir = os.path.join(args.data, "wav")
    for sub in ("clips", "prompts", "samples"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    with open(os.path.join(os.path.dirname(__file__), "selection", "readers.tsv")) as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    clips = _clips(wav_dir)

    model = OmniVoice.from_pretrained(args.model, device_map=args.device,
                                      dtype=torch.float32 if args.device == "cpu" else torch.float16)
    config = OmniVoiceGenerationConfig(guidance_scale=GUIDANCE, denoise=DENOISE)
    on_card = args.device != "cpu"
    whisper = WhisperModel(WHISPER, device="cuda" if on_card else "cpu", compute_type="float16" if on_card else "int8")
    voices = []
    for gender in GENDERS:
        chosen = [(r, _choose_clip(wav_dir, clips[r["speaker_id"]], whisper))
                  for r in spread(rows, set(clips), gender, args.count)]
        for r, c in chosen:
            if c is None:
                print(f"Skipped LibriTTS-R reader {r['speaker_id']}: no clip whose words Whisper heard as written",
                      flush=True)
        chosen = [(r, c) for r, c in chosen if c is not None]
        by_life = sorted(range(len(chosen)), key=lambda i: chosen[i][1][2])
        delivery = {i: delivery_word(rank, len(chosen)) for rank, i in enumerate(by_life)}
        for rank, (row, (uid, seconds, lively)) in enumerate(chosen):
            with open(os.path.join(wav_dir, uid + ".txt")) as fh:
                text = fh.read().strip()
            e = entry(row, rank, len(chosen), uid, text, round(seconds, 1), lively, delivery[rank])
            clip = os.path.join(args.out, e["clip"])
            _clean_clip(os.path.join(wav_dir, uid + ".wav"), clip)
            with open(clip[:-len(".wav")] + ".txt", "w") as fh:
                fh.write(text + "\n")
            prompt = model.create_voice_clone_prompt(ref_audio=clip, ref_text=text)
            prompt.save(os.path.join(args.out, "prompts", f"{e['id']}.pt"))
            torch.manual_seed(SEED)  # the same draw for every voice, so they differ by the voice only
            audio = model.generate(text=SAMPLE, voice_clone_prompt=prompt, generation_config=config)[0]
            sf.write(os.path.join(args.out, "samples", f"{e['id']}.wav"), audio, model.sampling_rate)
            voices.append(e)
            print(f"{e['id']}: {e['describe']} ({e['pitch_hz']:.0f} Hz, {e['wpm']:.0f} wpm) - {e['source']}",
                  flush=True)

    path = os.path.join(args.out, "voicebank.json")
    voices = keep_notes(voices, path)
    with open(path + ".part", "w") as fh:
        json.dump({"sample_line": SAMPLE, "voices": voices}, fh, indent=2)
    os.replace(path + ".part", path)
    print(f"Done - {len(voices)} voices; listen in {args.out}/samples, add notes in voicebank.json", flush=True)


if __name__ == "__main__":
    main()
