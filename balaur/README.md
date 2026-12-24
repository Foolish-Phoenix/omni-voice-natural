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

## Round 3: steady pitch (2026-12-21)

Round 2's step 1500 read with the flow the user wanted, but jumped up to an octave on some lines ("I suppose I
could take you home", passage 7: pitch rise 6.1 semitones, step 1000 2.8). Guidance 1.4 softened it (5.4).
Round 2's book dialogue had such jumps in it: in a sample of 132 of its lines, 20 % rose more than 5 semitones,
up to 12.8 (a child's "What?" squeaked an octave up). Round 3 trains on readers who voice a character a few
semitones up and come back down.

| Stage | What it does | Time |
|---|---|---|
| `-Stage round3` | merges round 2's step 1500 (`merged/round2`), measures each line's pitch rise once (`data3/pitch.tsv`, kept across runs): every round-2 book dialogue line and 3,000 round-1 narration lines; keeps dialogue up to 5 semitones and narration up to 4 (no Expresso), then 500 steps at learning rate 5e-5, a checkpoint every 100 | ~25 min measuring + ~30 min training |
| `-Stage judge3` | reads and measures every checkpoint at guidance 1.4, step 1500 at 1.4 as the base; pitch rise now counts in the score | ~15 min |
| `-Stage blend3`, `guide3`, `merge3` | as blend2, guide2 (default 1.25 and 1.5) and merge2, on round 3's checkpoints | minutes |

If the selection changes, delete `data3\tokens` before running round3 again (tokens are kept once made).

## Qwen3-TTS listening test (2026-12-21)

Qwen3-TTS (Apache 2.0, so a voice built on it could be sold) against Lyra, on the same texts: the Anne of Green
Gables scene and the first three private passages (else the public ones), each paragraph read whole.

    powershell -ExecutionPolicy Bypass -File setup-training.ps1 -Stage qwen

Runs Lyra's side in the training image (`balaur.qwen_lyra`: her clip as `lyra-clip.wav` + `.txt`, and
`0-lyra-r3/`), then Qwen in its own image (`balaur/qwen.Dockerfile` – qwen-tts needs transformers 4.57;
`balaur.qwen_test`): `1-qwen-clone` (Base 1.7B cloning Lyra – listening only, her clip is non-commercial),
`2-qwen-designed` (VoiceDesign 1.7B from a description, no real person), `3-qwen-designed-clone` (Base cloning that
designed voice – how a sellable narrator would be made). One model on the card at a time. `summary.txt` gives length
and words per minute. First run downloads ~9 GB of Qwen models into `E:\Balaur\lyra-training\hf`. Checked on CPU in
the cloud: all three read the scene's first paragraph word for word, at 200–214 words per minute (Lyra ~182).

## Fantasy reading for the next round (2026-12-21)

For whichever voice comes next (sellable: LibriVox is public domain, Libriheavy's labels Apache-2.0 – no Expresso,
no OmniVoice weights needed for the data itself). Lines keep their punctuation and quotes (`text_original`).

- Books: 68 picked by hand by title and author (`selection/fantasy_books.tsv`: 49 fantasy – Baum's Oz, Lang's fairy books, MacDonald,
  Kipling, Nesbit, Haggard, Burroughs, Grahame, Lofting … – and 19 "dark": ghost and gothic stories, at most a fifth of the hours).
- Readers: everyone with enough quoted fantasy in Libriheavy's medium set; one row group each forced-aligned
  (wav2vec2, as round 1): pace, the gap between words inside an unpunctuated phrase (p90), the pause at a quote's
  speech tag ("…," she said) and at commas, how even the pauses are, pitch rise. Kept: 140–185 wpm; ranked by tight
  phrases, a tag pause near 0.25 s, commas near 0.32 s, even pauses, moderate pitch.
- Lines: quotes first (split by a tag, then tagged, lead-in, other quotes), then narration with phrase marks, at most
  30 min per reader, about 30 h, each gender at least 40 %. Result: 45 of 87 measured readers, 5,735 lines,
  21.3 h (18.9 h quoted lines, 3.4 h dark, 45 % men) – fewer than 30 h because only 45 readers passed the pace
  filter and each gives at most 30 min.

| Step | What | Where |
|---|---|---|
| `python -m balaur.pick_fantasy scan / measure / choose --work <dir>` | the selection (done in the cloud) | writes `selection/fantasy.tsv` |
| `setup-training.ps1 -Stage fantasy` | downloads only the chosen row groups: 24 kHz WAV + punctuated text + train/dev manifests in `fantasy\`; no training, card untouched | the PC |

Not tokenized yet: the tokens belong to the model that trains on it (OmniVoice or Qwen3-TTS), which is still open.

## StyleTTS 2 on the sellable data (2026-12-21)

For a voice that can be sold (design: `docs/superpowers/specs/2026-12-21-styletts2-sellable-design.md`). Its own image
(`balaur/styletts.Dockerfile`: StyleTTS 2 at a pinned commit, espeak-ng); everything under `E:\Balaur\lyra-training\styletts`.
Trained only on round 1, round 2's book dialogue lines and the fantasy set – never Expresso (`balaur/styletts_data.py`).

| Stage | What | Time |
|---|---|---|
| `-Stage styletts-test` | the untrained LibriTTS model reads the listening texts with bank voices f12/m07 and Qwen's designed voice, into `qwen-test\4-styletts-base-*` / `5-styletts-base-designed` | minutes |
| `-Stage styletts-trial` | fetches the fantasy lines if needed, builds the lists, 30 steps on the longest lines; prints the card's memory peak | ~1 h first time (download) |
| `-Stage styletts` | the main training (2 epochs, a checkpoint every 500 steps, resumes), without the SLM stage | many hours |
| `-Stage styletts-polish-trial` | polish data from the newest checkpoint (1,500 lines, 60 % quoted), 20 steps; memory peak | ~30 min |
| `-Stage styletts-polish` | the polishing sweep: 2,000 steps, a checkpoint every 250, resumes | hours |
| `-Stage styletts-test -Name trained` | (or `polished`, `epoch-1`, `polish-2000`) that model reads the texts | minutes |

The polishing sweep (`balaur/styletts_polish.py`) is the authors' SLM adversarial stage on its own: only PL-BERT, its
projection, the prosody predictor and the style diffusion learn; the decoder and WavLM are frozen and recomputed in the
backward pass. The judge compares the model's own reading with the decoder's reading of the real timing, so timing and
melody are all it can judge; the true durations, pitch and loudness stay as anchors every step.

**On the PC (RTX 3060 Ti, 2026-12-22):** the defaults peaked at 17.65 GB (Windows spills into system RAM: no crash,
but 37 s a step). `BALAUR_STYLETTS_MAX_LEN=80` and `BALAUR_STYLETTS_MAX_SECONDS=8` brought it to 8.9–9.1 GB, about 5 s a
step: 6,771 steps per epoch, ~20 h for both. Batch 1 is not an option (the authors' script squeezes the batch away). A
24 GB rented card at the defaults is the fallback if the short crops hurt long sentences.

Narrator candidates while training runs: `-Stage narrator -Cpu` designs each candidate's ten-second clip on the
processor (4 threads, its own container `balaur-narrator-cpu`; the training and the card are not touched) into
`narrators\<candidate>\voice.wav`; the Drive uploads take them to "Balaur training previews\narrators". The full
readings come later with `-Stage narrator` on the card.

Previews on the phone: `-Stage previews-setup` (a second admin window is fine while training runs) puts rclone into
`E:\Balaur\tools\rclone`, asks for a Google sign-in once (scope `drive.file`: it sees only what it uploads), then copies
`qwen-test\[456]-styletts-*\*.wav` to the Drive folder "Balaur training previews" every 2 minutes while its window is
open. StyleTTS stages started after the sign-in upload by themselves.
If Google says rclone's shared sign-in app "has reached its sign-in rate limit", wait an hour, or use an own app:
`$env:BALAUR_DRIVE_CLIENT_ID` and `$env:BALAUR_DRIVE_CLIENT_SECRET` (a Desktop OAuth client from Google Cloud, Drive API
on, you as a test user) in the window before `-Stage previews-setup`. They stay in `E:\Balaur\tools\rclone\rclone.conf`,
never in the repo.

Listening checks while it trains: every 1,000 steps (`BALAUR_STYLETTS_LISTEN_EVERY`, 0 turns it off) the training
saves a weights-only copy to `qwen-test\listen\step-NNNNN.pth` and reads passage-1 with it on the CPU (4 threads) beside
the run, into `qwen-test\4-styletts-step-NNNNN-f12`, `…-m07` and a `6-…` folder per narrator candidate; the copy is deleted
when the reading is done, its log stays in `qwen-test\listen`. The training does not wait for it.

Out of memory in a trial: `BALAUR_STYLETTS_BATCH` / `BALAUR_STYLETTS_MAX_LEN` / `BALAUR_STYLETTS_MAX_SECONDS` (main) and
`BALAUR_POLISH_BATCH` / `BALAUR_POLISH_CROP` (sweep): set one in the PowerShell window first
(`$env:BALAUR_STYLETTS_BATCH = '1'`) and run the stage again – the setup script passes them into the container. A changed training checkpoint needs
`styletts\polish` deleted before the polish stages (its data is made from that checkpoint).

**Long-lines experiment (2026-12-23):** the main run saw lines of at most 8 s with a 1 s crop, and the user heard its
readers lift at phrase ends where the base model paused to breathe. `-Stage styletts-long-trial` then
`-Stage styletts-long` train a separate run (`styletts\run-long`, lists in `styletts\data-long`) from the LibriTTS
model on 1,500 lines of 7–14 s, a 1.5 s crop, 3 epochs, a listening check every 250 steps (`…-long-step-NNNNN-…`);
`BALAUR_LONG_MIN_SECONDS`, `_MAX_SECONDS`, `_LINES`, `_MAX_LEN`, `_EPOCHS`, `_LISTEN_EVERY` change it. Then
`-Stage styletts-test -Name long`. `python -m balaur.phrase_end <wav> …` measures phrase ends (semitones from the
phrase's middle to its last 0.3 s; Qwen's velvet falls about 2.4, the main run's velvet about 0.4).

## Narrator candidates: a sultry reader (2026-12-22)

The user wants a sultry book reader. A sellable narrator can't be a real person's voice, so the candidates are designed
from a description alone with Qwen3-TTS VoiceDesign (Apache 2.0; `balaur/narrator.py`, the Qwen image): three women,
low, warm and unhurried – `sultry-velvet`, `sultry-smoky`, `sultry-honey`. Each gets a ten-second reference clip
(`voice.wav` + `voice.txt`, what StyleTTS 2 takes as the voice) and reads the scene and the first passage.

| Stage | What | Time |
|---|---|---|
| `-Stage narrator` | builds the Qwen image if needed (first time ~9 GB of models into `hf\`), designs the candidates into `narrators\<name>\` | ~10 min after the download |
| `-Stage styletts-test` | now also reads with every candidate: `qwen-test\6-styletts-<model>-<candidate>` | minutes |

Delete a candidate's folder to design it again. After training, `-Stage styletts-test -Name trained` reads with them
through our model – the chosen one becomes the narrator's voice.

## The Qwen book reader: velvet (2026-12-23)
The user preferred Qwen3-TTS reading the designed voice velvet over every OmniVoice Lyra and over StyleTTS, so it reads
the books without any training: `-Stage qwen-server` runs `balaur/qwen_server.py` in the Qwen image as container
`balaur-qwen` on port 4124 (lean by default: each request read in one go, quotes and all, like the test passages - a second take only for a plainly broken one, only pauses over 1.2 s shortened, her endings kept; `$env:QWEN_MODE = 'pieces'` before the stage brings back the earlier way, `'flow'` reads two sentences at a time with the two before as context and a running judge against swings; pieces of a request read together in one pass; `$env:QWEN_BATCH = '1'` before the
stage reads them one by one), in OmniVoice's place (same requests, same firewall rule; OmniVoice is stopped, not
removed). Velvet's sample is copied to `E:\Balaur\qwen-server\voices\velvet` (from `E:\Balaur\voices\velvet` or
`narrators\sultry-velvet`); more clips of her in `voices\velvet\extra\` steady her voice (speaker embeddings averaged
with the sample's, after Baseten's Qwen3-TTS write-up). Cast characters read with the voice bank's clips
(`voicebank\clips`, read-only). Each request: quotes and narration apart (a short tag stays with its quote), pieces
over 260 characters split at sentence ends, each piece read up to 3 times until its pace is 100–240 wpm, no gap
over 1.5 s and not 6 dB louder than her sample (shouted); pauses over 0.5 s are shortened. The Balaur server needs
`BOOK_OMNIVOICE_MODEL=qwen-velvet` (it then sends names as plain words, not OmniVoice's sound codes). A training stage
stops whichever reader runs and starts it again afterwards. Back to Lyra: `docker stop balaur-qwen; docker start
balaur-omnivoice`.
Velvet's base clip (2026-12-23): her designed sample is one sentence with one comma, so Qwen has little of her pausing
and phrase endings to copy. `-Stage velvet-clips` has Qwen read four short passages written for it (18–22 s, several
sentences) as her, two takes each, into `velvet-clips\` (and Drive) with `summary.txt` (pace, longest pause, phrase-end
fall); `-Stage velvet-pick -Name road-2` makes the chosen take her sample for the Qwen reader (the old one moves to
`extra\`, where its speaker embedding still steadies her) and restarts the reader.
