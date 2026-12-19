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

## In the cloud

`python -m balaur.pick_readers --work <scratch>` measures ~10 recordings per reader (forced alignment with
wav2vec2-base-960h) and writes `balaur/selection/`. Licence of the recordings: see `balaur/selection/ATTRIBUTION.md`.
