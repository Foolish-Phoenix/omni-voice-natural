# Lyra's relaxed narration (Balaur)

OmniVoice says every small word ("of", "as", "is") with full weight. This folder retrains it lightly (LoRA) on
LibriTTS-R readers whose small words are light and whose words run together, picked by measurement. Design:
`docs/superpowers/specs/2026-12-19-relaxed-narration-lora-design.md`; plan: `docs/superpowers/plans/2026-12-19-relaxed-narration-lora.md`.

## On the PC (PowerShell as administrator)

Download `setup-training.ps1` from this repository and run it with a stage:

| Stage | What it does | Time |
|---|---|---|
| `-Stage trial` | builds the image, downloads the chosen recordings, makes audio tokens, trains 50 steps | first time about 1 h (downloads), then minutes |
| `-Stage full` | trains 4,000 steps, a checkpoint every 500 | hours – run again to resume if it stops |
| `-Stage judge` | reads the test passages in Lyra's voice with the base model and every checkpoint, measures them | about an hour |
| `-Stage merge -Checkpoint N -Name lyra-relaxed` | makes a standalone model from the checkpoint you picked | minutes |

Everything is in `E:\Balaur\lyra-training`: `data\` (recordings, ~3 GB, plus tokens), `exp\` (checkpoints, ~2 GB
each – delete the ones you don't keep), `judge\` (renders and `report.md`), `merged\`, `hf\` (model downloads).
Lyra's reading (`balaur-omnivoice`) is stopped while a stage runs and started again after – only if it was running before, also when you stop a run with Ctrl+C. Chatterbox must be
stopped (`docker stop chatterbox-tts-api-uv-gpu`).

The recordings are downloaded in LibriTTS-R's own batches (about 400 MB each), and each batch is deleted once its
chosen recordings are copied, so the download is larger than what stays on disk.

To undo everything: `docker rmi balaur-lyra-training` and delete `E:\Balaur\lyra-training`.

Optional: save the book passages Claude sends you as `E:\Balaur\lyra-training\passages-private.txt` – the judge
reads them too (they are never committed).

## Round 2: dialogue and split quotes

Round 1 (step 4000) made pauses smoother but left small words as heavy and final consonants uneven. Round 2 trains a
fresh LoRA on top of round 1 merged in (`/work/merged/round1`), 1,500 steps, a checkpoint every 250, on:

- round 1's relaxed LibriTTS-R readers (once);
- LibriTTS-R book lines where a speech tag splits a quote (`"Well," said Matthew, "I suppose."`) or follows one,
  from the same relaxed readers' pace range (`balaur/selection/dialogue.tsv`, `balaur/pick_dialogue.py`) – so Lyra
  learns the short pause around a speech tag and how a character cut mid-sentence carries on;
- Expresso's improvised conversations (four studio actors, natural styles only; Lyra's own speaker ex02 twice over):
  the 36 GB archive is streamed once and only the kept speech is cut out at Expresso's own speech segments
  (`balaur/expresso/VAD_segments.txt`), then Whisper medium.en writes what is said, fillers included, and unsure
  stretches are dropped (`balaur/expresso.py`).

| Stage | What it does | Time |
|---|---|---|
| `-Stage round2` | merges round 1, streams Expresso, transcribes it, fetches the dialogue lines, tokens, trains | first time ~6 h; run again to resume |
| `-Stage judge2` | reads the passages with round 1 (the base) and each round-2 checkpoint; `judge2\report.md` | about an hour |
| `-Stage blend2 -Blend 1000,1500` | one adapter exactly halfway between two checkpoints (`balaur/blend.py`: both changes kept, stacked to rank 32), read and measured next to them in `judge2` | ~5 min |
| `-Stage blend2 -Blend 1000,1500 -Share 25` | the same, leaning toward the second (a quarter of 1000, three quarters of 1500): `blend-1000-1500-25` | ~5 min |
| `-Stage blend2 -Blend 1250,blend-1000-1500-10 -Share 15` | a blend blended again with a checkpoint: `blend-1250-b1000-1500-10-15` | ~5 min |
| `-Stage guide2 -Checkpoint 1500` (or `-Blend blend-…`) | guidance test: that reading again at guidance 1.0 and 1.25, and at 1.5 with another draw (`step-1500-g1.0`, `-g1.25`, `-draw2`); the report gains **pitch rise** (how far the highest phrase climbs above Lyra's usual pitch, semitones) | ~10 min |
| `-Stage merge2 -Checkpoint N -Name lyra-dialogue` (or `-Blend 1000,1500 [-Share 25]`) | a standalone model from the round-2 checkpoint you picked | minutes |

The judge also measures pause evenness (the spread of pauses after the same kind of punctuation – colons, semicolons,
dashes and list commas count as commas), the pause around speech tags inside a quote (shown, not scored), and how
evenly word-final k/t/p are released (dB spread of the 2.5–8 kHz burst at the word's end). Scoring adds each measure as
a share of the base's. Extra disk: Expresso's kept speech ~8 GB in `expresso\`, `data2\` tokens, round 1 merged ~2.5 GB.
If `passages-private.txt` is in your Downloads folder it is copied into `E:\Balaur\lyra-training` once.

## In the cloud

`python -m balaur.pick_readers --work <scratch>` measures ~10 recordings per reader (forced alignment with
wav2vec2-base-960h) and writes `balaur/selection/`. `python -m balaur.pick_dialogue --progress <scratch>/pick/progress.jsonl`
scans every train.clean batch's text for split and tagged quotes and writes `balaur/selection/dialogue.tsv`. Licence of the recordings: see `balaur/selection/ATTRIBUTION.md`.
