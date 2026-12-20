"""Judge Lyra's checkpoints: the base model and every LoRA checkpoint read the same passages in Lyra's voice,
then each is measured – small-word share, phrase gaps, pace, Whisper word errors, likeness to Lyra's clip.

    python -m balaur.judge --runs /work/exp/lyra --voices /voices --work /work

Writes /work/judge/<name>/<n>.wav and /work/judge/report.md. Finished readings are kept in
/work/judge/results.jsonl, so a rerun only does what is missing.
"""

import argparse
import glob
import json
import os
import re
from statistics import mean, median
from typing import NamedTuple, Optional

BASE_MODEL = "k2-fsa/OmniVoice"
VOICE = "lyra-ov"
GUIDANCE = 1.5            # the Balaur server's setting
DENOISE = False           # the Balaur server's setting
PACE_WINDOW = (150.0, 170.0)
PACE_SLACK = 0.05
MAX_EXTRA_WER = 0.02
MAX_LIKENESS_LOSS = 0.03
EVAL_MODELS = "k2-fsa/TTS_eval_models"
WHISPER = "small.en"
SIM_RATE = 16000
SEED = 1234
DRAW2 = 1000              # the guidance test's second draw: seeds moved by this much
PITCH_HZ = (80.0, 500.0)  # pitch search range for the pitch-rise measure
PITCH_FRAME = 2048        # samples per pitch window (several periods of 80 Hz at 24 kHz)
PITCH_HOP_S = 0.01

STEP = re.compile(r"checkpoint-(\d+)$")
# blends (balaur/blend.py): blend-A-B[-PCT], a blend blended again as blend-A-bX-...[-PCT]; judged as they were made
BLEND = re.compile(r"blend-[0-9b-]+$")  # two checkpoints blended (balaur/blend.py), judged after the steps


class Result(NamedTuple):
    name: str
    share: float
    gap: float
    wpm: float
    wer: float
    similarity: float
    # round 2 (missing in round 1's results.jsonl): spread of pauses at the same punctuation (s),
    # pause around speech tags that split a quote (s, shown only), spread of k/t/p releases (dB)
    pause_spread: Optional[float] = None
    split_pause: Optional[float] = None
    burst_spread: Optional[float] = None
    # largest rise of a phrase above the reader's usual pitch, over all passages (semitones, scored: lower)
    pitch_rise: Optional[float] = None


class Reading(NamedTuple):
    name: str
    adapter: str
    guidance: float = GUIDANCE
    seed: int = SEED


def variants(name: str, adapter: str, guidances: list, usual: float = GUIDANCE) -> list:
    """The guidance test: one checkpoint read again at each guidance, and once more at the server's guidance with
    another draw (does the reading change with the draw, or with the model?)."""
    return ([Reading(f"{name}-g{g}", adapter, g) for g in guidances]
            + [Reading(f"{name}-draw2", adapter, usual, SEED + DRAW2)])


SCORED = ("share", "gap", "pause_spread", "burst_spread", "pitch_rise")


def _ratio(value: Optional[float], base: Optional[float]) -> float:
    if value is None or base is None:
        return 1.0
    return value / base if base > 0 else value


def _score(r: Result, base: Result) -> float:
    """Each measure as a share of the base's, summed (lower = lighter, smoother, steadier); a raw value when the
    base measured 0, nothing when either is missing."""
    return sum(_ratio(getattr(r, f), getattr(base, f)) for f in SCORED)


def rank(base: Result, candidates: list, top: int = 3) -> list:
    def passes(r: Result) -> bool:
        in_window = PACE_WINDOW[0] <= r.wpm <= PACE_WINDOW[1]
        near_base = abs(r.wpm - base.wpm) <= PACE_SLACK * base.wpm
        return (r.wer <= base.wer + MAX_EXTRA_WER and r.similarity >= base.similarity - MAX_LIKENESS_LOSS
                and (in_window or near_base))

    return sorted((r for r in candidates if passes(r)), key=lambda r: (_score(r, base), r.name))[:top]


# ---------------------------------------------------------------- reading and measuring (needs the GPU)

def passages(paths: list) -> list:
    """Paragraphs separated by blank lines; lines starting with # are notes."""
    out = []
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            text = "\n".join(line for line in fh.read().splitlines() if not line.startswith("#"))
        out.extend(" ".join(p.split()) for p in text.split("\n\n") if p.strip())
    return out


def word_errors(reference: str, heard: str) -> tuple:
    """(edits, reference words) – word-level edit distance on alignable words."""
    from balaur.align import alignable_words

    ref, hyp = alignable_words(reference), alignable_words(heard)
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1], len(ref)


def needs_reading(out: str, name: str, count: int) -> bool:
    """A reading is done when all its passages are on disk (a rerun after a crash reads only what is missing)."""
    return not all(os.path.exists(os.path.join(out, name, f"{i}.wav")) for i in range(1, count + 1))


def _checkpoints(runs: str) -> list:
    found = [(int(STEP.search(p).group(1)), p) for p in glob.glob(os.path.join(runs, "checkpoint-*")) if STEP.search(p)]
    def made(path: str) -> tuple:
        return os.path.getmtime(os.path.join(path, "adapter_config.json")), os.path.basename(path)

    blends = sorted((made(p), p) for p in glob.glob(os.path.join(runs, "blend-*"))
                    if BLEND.search(p) and os.path.exists(os.path.join(p, "adapter_config.json")))
    named = [(f"step-{n}", p) for n, p in sorted(found)] + [(os.path.basename(p), p) for _, p in blends]
    return [(n, p) for n, p in named if os.path.exists(os.path.join(p, "adapter_config.json"))]


def _load_model(adapter: str = "", base_model: str = BASE_MODEL):
    import torch
    from omnivoice import OmniVoice

    model = OmniVoice.from_pretrained(base_model, device_map="cuda:0", dtype=torch.float16)
    if adapter:
        from omnivoice.utils.lora import load_lora_adapter

        model = load_lora_adapter(model, adapter)
    return model


def _similarity_model():
    import torch
    from huggingface_hub import snapshot_download
    from omnivoice.eval.models.ecapa_tdnn_wavlm import ECAPA_TDNN_WAVLM

    root = snapshot_download(EVAL_MODELS, allow_patterns=["speaker_similarity/wavlm_large*"])
    model = ECAPA_TDNN_WAVLM(feat_dim=1024, channels=512, emb_dim=256, sr=SIM_RATE,
                             ssl_model_path=os.path.join(root, "speaker_similarity/wavlm_large/"))
    state = torch.load(os.path.join(root, "speaker_similarity/wavlm_large_finetune.pth"), map_location="cpu")
    model.load_state_dict(state["model"], strict=False)
    return model.to("cuda:0").eval()


def _embedding(model, path: str):
    import torch
    from omnivoice.eval.utils import load_eval_waveform

    with torch.no_grad():
        return model([load_eval_waveform(path, SIM_RATE, device=torch.device("cuda:0"), max_seconds=120)])


def _whisper_input(path: str):
    """16 kHz mono samples for Whisper: its own file reader breaks on the image's PyAV (metadata_errors)."""
    from omnivoice.eval.utils import load_eval_waveform

    return load_eval_waveform(path, SIM_RATE).cpu().numpy().astype("float32")


def _pitch_rise(wav, rate: int, words: list) -> Optional[float]:
    import librosa
    import numpy as np

    from balaur.prosody import pitch_rise

    hop = int(rate * PITCH_HOP_S)
    hz, _, _ = librosa.pyin(np.asarray(wav, dtype="float32"), fmin=PITCH_HZ[0], fmax=PITCH_HZ[1], sr=rate,
                            frame_length=PITCH_FRAME, hop_length=hop)
    return pitch_rise([i * hop / rate for i in range(len(hz))], [float(f) for f in hz], words)


def _pitch_only(wavs: list, texts: list) -> Optional[float]:
    """Pitch rise alone, for readings measured before it existed."""
    import soundfile as sf

    from balaur.align import align

    rises = []
    for path, text in zip(wavs, texts):
        wav, rate = sf.read(path, dtype="float32")
        words = align(wav, rate, text)
        rises.append(_pitch_rise(wav, rate, words) if words else None)
    return _max([r for r in rises if r is not None])


def _max(values: list) -> Optional[float]:
    return max(values) if values else None


def _measure(name: str, wavs: list, texts: list, reference_emb, whisper, sim_model) -> Result:
    import soundfile as sf
    import torch

    from balaur.align import align
    from balaur.prosody import (burst_spread, final_stop_bursts, pace_wpm, pause_spread, phrase_gap, sentence_ends,
                                small_word_share, split_pause)

    shares, gaps, paces, edits, total, likeness = [], [], [], 0, 0, []
    spreads, splits, bursts, rises = [], [], [], []
    for path, text in zip(wavs, texts):
        wav, rate = sf.read(path, dtype="float32")
        words = align(wav, rate, text)
        if words:
            values = (small_word_share(words), phrase_gap(words, sentence_ends(" ".join(w.text for w in words))),
                      pace_wpm(words))
            if None not in values:
                shares.append(values[0]), gaps.append(values[1]), paces.append(values[2])
            spreads.append(pause_spread(words)), splits.append(split_pause(words))
            bursts += final_stop_bursts(wav, rate, words)
            rises.append(_pitch_rise(wav, rate, words))
        segments, _ = whisper.transcribe(_whisper_input(path), language="en", beam_size=5)
        e, n = word_errors(text, " ".join(s.text for s in segments))
        edits, total = edits + e, total + n
        likeness.append(float(torch.nn.functional.cosine_similarity(reference_emb, _embedding(sim_model, path), dim=-1)))
    if not shares:
        raise RuntimeError(f"{name}: no passage could be measured")
    return Result(name, median(shares), median(gaps), median(paces), edits / max(total, 1), mean(likeness),
                  _median([v for v in spreads if v is not None]), _median([v for v in splits if v is not None]),
                  burst_spread(bursts), _max([v for v in rises if v is not None]))


def _median(values: list) -> Optional[float]:
    return median(values) if values else None


def _fmt(value: Optional[float], spec: str) -> str:
    return "–" if value is None else format(value, spec)


def _report(base: Result, results: list, top: list, path: str) -> None:
    chosen = {r.name for r in top}
    lines = ["# Lyra checkpoints", "",
             "Lower small-word share and phrase gap = lighter, more blended reading. Gated: faster or slower than "
             "150–170 wpm (and more than 5 % off the base), > 2 points more word errors, or > 0.03 less like Lyra.",
             "Lower pause spread = the same punctuation gets the same pause; lower k/t/p spread = final consonants "
             "released alike. Split pause = the pause around a speech tag inside a quote (shown, not scored). Pitch rise = "
             "how far the highest phrase climbs above Lyra's usual pitch, worst passage, in semitones (12 = an octave; "
             "lower is steadier, scored).", "",
             "| reading | small-word share | phrase gap (s) | pause spread (s) | split pause (s) | k/t/p spread (dB) "
             "| pitch rise (st) | words/min | word errors | likeness | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in [base] + results:
        verdict = "base" if r is base else ("**top pick**" if r.name in chosen else
                                             ("passes" if rank(base, [r]) else "gated out"))
        lines.append(f"| {r.name} | {r.share:.3f} | {r.gap:.3f} | {_fmt(r.pause_spread, '.3f')} | "
                     f"{_fmt(r.split_pause, '.3f')} | {_fmt(r.burst_spread, '.1f')} | {_fmt(r.pitch_rise, '.1f')} | {r.wpm:.0f} | {r.wer:.1%} | {r.similarity:.3f} | {verdict} |")
    lines += ["", "Listen to: " + (", ".join(f"`judge/{r.name}/`" for r in top) or "none passed – tell Claude")]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _save(path: str, done: dict) -> None:
    with open(path + ".part", "w") as fh:
        fh.write("".join(json.dumps(r._asdict()) + "\n" for r in done.values()))
    os.replace(path + ".part", path)


def main() -> None:
    import torch

    # Nothing here trains: without this the decoded reference clip keeps gradients and .numpy() refuses it
    with torch.inference_mode():
        _read_and_measure()


def _read_and_measure() -> None:
    import gc

    import soundfile as sf
    import torch
    from faster_whisper import WhisperModel
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig, VoiceClonePrompt

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="/work/exp/lyra")
    ap.add_argument("--voices", default="/voices")
    ap.add_argument("--work", default="/work")
    ap.add_argument("--base-model", default=BASE_MODEL, help="the model the checkpoints were trained on")
    ap.add_argument("--out", default="", help="where readings and the report go (default WORK/judge)")
    ap.add_argument("--variants", default="", help="guidance test: a reading's name (step-1500, blend-…) read again")
    ap.add_argument("--guidances", default="1.0,1.25", help="the guidance test's guidances")
    ap.add_argument("--guidance", type=float, default=GUIDANCE, help="guidance for every reading (round 3: 1.4)")
    args = ap.parse_args()

    here = os.path.dirname(__file__)
    texts = passages([os.path.join(here, "passages.txt"), os.path.join(args.work, "passages-private.txt")])
    out = args.out or os.path.join(args.work, "judge")
    os.makedirs(out, exist_ok=True)
    prompt = VoiceClonePrompt.load(os.path.join(args.voices, f"{VOICE}.pt"))
    saved = os.path.join(out, "results.jsonl")
    done = {}
    if os.path.exists(saved):
        with open(saved) as fh:
            done = {r["name"]: Result(**r) for r in map(json.loads, fh) if r}

    # the measuring models first: a missing one stops here, not after an hour of reading
    whisper = WhisperModel(WHISPER, device="cuda", compute_type="float16")
    sim_model = _similarity_model()

    readings = [Reading("base", "", args.guidance)] + [Reading(n, a, args.guidance) for n, a in _checkpoints(args.runs)]
    if args.variants:
        found = [r for r in readings if r.name == args.variants]
        if not found:
            raise SystemExit(f"No reading named {args.variants}: " + ", ".join(r.name for r in readings))
        readings += variants(found[0].name, found[0].adapter, [float(g) for g in args.guidances.split(",")],
                             args.guidance)
    reference = os.path.join(out, "lyra-clip.wav")
    for name, adapter, guidance, seed in readings:
        if name in done or (os.path.exists(reference) and not needs_reading(out, name, len(texts))):
            continue
        model = _load_model(adapter, args.base_model)
        if not os.path.exists(reference):
            tokens = prompt.ref_audio_tokens.to(model.audio_tokenizer.device).unsqueeze(0)
            sf.write(reference, model.audio_tokenizer.decode(tokens).audio_values[0].cpu().float().numpy().squeeze(),
                     model.sampling_rate)
        os.makedirs(os.path.join(out, name), exist_ok=True)
        config = OmniVoiceGenerationConfig(guidance_scale=guidance, denoise=DENOISE)
        for i, text in enumerate(texts, 1):
            torch.manual_seed(seed + i)  # the same draw for every reading, so they differ by the model only
            audio = model.generate(text=text, voice_clone_prompt=prompt, generation_config=config)[0]
            sf.write(os.path.join(out, name, f"{i}.wav"), audio, model.sampling_rate)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Read: {name}", flush=True)

    reference_emb = _embedding(sim_model, reference)
    for name, *_ in readings:
        wavs = [os.path.join(out, name, f"{i}.wav") for i in range(1, len(texts) + 1)]
        if name in done:
            if done[name].pitch_rise is None:  # measured before pitch rise existed
                done[name] = done[name]._replace(pitch_rise=_pitch_only(wavs, texts))
                _save(saved, done)
            continue
        done[name] = _measure(name, wavs, texts, reference_emb, whisper, sim_model)
        _save(saved, done)
        print(f"Measured: {name}", flush=True)

    base = done["base"]
    results = [done[r.name] for r in readings[1:]]
    top = rank(base, results)
    _report(base, results, top, os.path.join(out, "report.md"))
    print(f"Top picks: {', '.join(r.name for r in top) or 'none'} – see {out}/report.md")


if __name__ == "__main__":
    main()
