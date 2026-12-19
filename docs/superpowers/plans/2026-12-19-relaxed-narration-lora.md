# Relaxed Narration LoRA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Teach OmniVoice to say small words lightly and blend them, by training a LoRA adapter on measured, relaxed LibriTTS-R narrators, then serve the chosen adapter to Lyra.

**Architecture:** A new `balaur/` package in this fork measures word timing (forced alignment) to pick readers in the cloud, then a Docker image on the PC fetches only those utterances, tokenizes them and runs upstream's LoRA training on one 8 GB card. A judge renders fixed passages per checkpoint and ranks them by the same measures plus Whisper errors and voice likeness. The Balaur server (RayBanClaude repo) loads a merged copy of the chosen checkpoint and names it in its speech header.

**Tech Stack:** Python 3.12, torch/torchaudio 2.8 (cu128), torchaudio `MMS_FA` forced aligner, pyarrow + huggingface_hub, upstream `omnivoice` training/merge CLIs, faster-whisper, Docker Desktop (WSL) on Windows, PowerShell; Bun/TypeScript for the channel change.

**Spec:** `docs/superpowers/specs/2026-12-19-relaxed-narration-lora-design.md`

## Global Constraints

- Nothing on the PC's C: drive – images, data, checkpoints on E: (`E:\Balaur\lyra-training`).
- No voice clips, audio, book text or weights in any repository; CC BY 4.0 attribution for LibriTTS-R kept with the list.
- Everything in English. Apache-2.0 for this code; every change from upstream listed in `NOTICE`.
- Pace target about 150–170 words a minute; reader pace window about 140–185 wpm; training data ~20–30 h, both women and men.
- One GPU, `sdpa`, bf16, checkpoints every 500 steps; `balaur-omnivoice` stopped while training runs.
- The Triton libcuda fix (`TRITON_LIBCUDA_PATH`) applies to training and judging.
- RayBanClaude repo rules for Task 7: typescript-patterns-enforcer (no magic numbers → `lib/constants.ts`, no for/while/switch), MCP SDK stays `~1.32`, `cd channel && bun test` green; server-side pushes allowed.
- Commit trailer on every commit:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_015y2Yr7CfYj7A16vjvHrn1K`

## Review Focus

1. An utterance with no small words, one word, or words the aligner can't place → measures return `None` for it and the reader is judged on the rest; never a crash or a zero that wins the ranking.
2. LibriTTS-R text with digits, abbreviations or odd punctuation → alignment uses the dataset's normalized text and drops characters the aligner has no label for.
3. The PC download stops halfway (Wi-Fi, PC sleep) → a rerun skips finished files and completes; no half-written WAV in the manifest.
4. Chatterbox or OmniVoice still holding the card → the setup stops with a plain message naming the container, instead of an out-of-memory crash mid-run.
5. A checkpoint that is faster, garbles words or drifts from Lyra's voice → it is gated out of the ranking even if its small words are shortest.

---

### Task 1: Prosody measures

**Files:**
- Create: `balaur/__init__.py`, `balaur/prosody.py`
- Test: `tests/balaur/test_prosody.py`

**Interfaces:**
- Produces:
  - `Word = NamedTuple("Word", [("text", str), ("start", float), ("end", float)])`
  - `FUNCTION_WORDS: frozenset[str]` = the, a, an, of, to, as, is, in, on, and, at, for, it, that, was, with, his, her, he, she, i, you, but, or, be, by, from, had, have, not, are, were, this, my, me, we, they, them, so, if, then, than, into, would, could, there, their, been, has, do, did, just, up, out, all, no
  - `syllables(word: str) -> int` (vowel-group count, minimum 1)
  - `small_word_share(words: list[Word]) -> float | None` – median seconds-per-syllable of function words ÷ median seconds-per-syllable of other words; `None` when either group has fewer than 2 words
  - `phrase_gap(words: list[Word], sentence_ends: set[int]) -> float | None` – median silence between consecutive words, skipping gaps after word indexes in `sentence_ends`; `None` with fewer than 2 gaps
  - `pace_wpm(words: list[Word]) -> float | None` – words ÷ (last end − first start) × 60; `None` under 3 words
  - `sentence_ends(text: str) -> set[int]` – word indexes followed by `. ! ? ; :` or a closing quote after them

- [ ] **Step 1: Write the failing tests** – `test_small_words_light`: words `[("the",0,.1),("garden",.1,.6),("of",.6,.68),("roses",.7,1.2)]` → share < 0.5; `test_share_none_without_small_words`: `[("garden",..),("roses",..)]` → `None`; `test_phrase_gap_skips_sentence_end`: gaps 0.05, 0.8 (after index of "end."), 0.07 → 0.06; `test_pace`: 10 words over 4.0 s → 150.0; `test_pace_none_short`; `test_syllables`: "the"→1, "garden"→2, "rhythm"→1, "beautiful"→3.
- [ ] **Step 2: Run** `pytest tests/balaur/test_prosody.py -v` – Expected: FAIL, `ModuleNotFoundError: balaur`.
- [ ] **Step 3: Implement `balaur/prosody.py`** with the signatures above (statistics.median; words lower-cased and stripped of punctuation before the function-word check).
- [ ] **Step 4: Run** the same command – Expected: 6 passed.
- [ ] **Step 5: Commit** `feat(balaur): word-timing measures for relaxed narration`.

### Task 2: Forced aligner

**Files:**
- Create: `balaur/align.py`
- Test: `tests/balaur/test_align.py`

**Interfaces:**
- Consumes: `Word` from Task 1.
- Produces:
  - `alignable_words(text: str) -> list[str]` – lower-case, apostrophes kept, every character outside the aligner's labels (`a–z`, `'`) dropped, empty words removed
  - `align(wav: numpy.ndarray, sample_rate: int, text: str) -> list[Word] | None` – torchaudio `MMS_FA` bundle (loaded once, CPU or CUDA), resampled to the bundle's rate; `None` if the text has no alignable word or alignment raises

- [ ] **Step 1: Write the failing tests** – `test_alignable_words`: `"Mr. Smith's 3 dogs—ran!"` → `["mr", "smith's", "dogs", "ran"]`; `test_align_none_without_words`: `align(np.zeros(16000), 16000, "123 —")` is `None`; `test_align_real` (skipped unless `BALAUR_ALIGN_TEST=1`): align one LibriTTS-R utterance downloaded in the test; word count equals `len(alignable_words(text))`, starts increase, every `end > start`.
- [ ] **Step 2: Run** `pytest tests/balaur/test_align.py -v` – Expected: FAIL, import error.
- [ ] **Step 3: Implement `balaur/align.py`.**
- [ ] **Step 4: Run** with `BALAUR_ALIGN_TEST=1` once in the cloud – Expected: 3 passed (the real one downloads the MMS_FA model, ~1.2 GB, from download.pytorch.org; if that host is refused, use the bundle from Hugging Face and record the ruling).
- [ ] **Step 5: Commit** `feat(balaur): forced word alignment`.

### Task 3: Pick the readers (runs in the cloud)

**Files:**
- Create: `balaur/pick_readers.py`, `data/selection/ATTRIBUTION.md`
- Output (committed after the run): `data/selection/readers.tsv`, `data/selection/utterances.tsv`
- Test: `tests/balaur/test_pick_readers.py`

**Interfaces:**
- Consumes: `align`, `alignable_words` (Task 2); `small_word_share`, `phrase_gap`, `pace_wpm`, `sentence_ends` (Task 1).
- Produces:
  - `ReaderStats = NamedTuple(speaker_id: str, share: float, gap: float, wpm: float, pitch_hz: float, hours: float, n_measured: int)`
  - `select_readers(stats: list[ReaderStats], target_hours: float = 25.0, cap_hours: float = 0.5, wpm_range: tuple[float, float] = (140.0, 185.0), min_gender_share: float = 0.4) -> list[str]`
  - TSV columns – `readers.tsv`: `speaker_id share gap wpm pitch_hz gender hours`; `utterances.tsv`: `id speaker_id split parquet_file`
  - CLI: `python -m balaur.pick_readers --per-reader 10 --out data/selection`

Selection rule (the algorithm the tests pin): drop readers outside `wpm_range` or with `n_measured < 5`; score = z(share) + z(gap) (lower is better); gender by median pitch (< 165 Hz → "m", else "f"); walk the ranking taking readers, each counted at `min(hours, cap_hours)`, until `target_hours`, but while one gender is under `min_gender_share` of the taken hours prefer the next reader of the other gender; stop if the ranking runs out.

- [ ] **Step 1: Write the failing tests** – `test_drops_fast_and_slow`; `test_prefers_light_small_words` (two readers same gap, lower share chosen first); `test_cap_limits_one_reader` (one reader with 10 h counts 0.5 h, so ≥ 50 readers are needed for 25 h); `test_gender_balance` (60 top-ranked "f" readers and 60 lower "m" → taken hours per gender ≥ 40 %); `test_runs_out_gracefully` (5 readers, returns all 5).
- [ ] **Step 2: Run** `pytest tests/balaur/test_pick_readers.py -v` – Expected: FAIL, import error.
- [ ] **Step 3: Implement** `select_readers` and the CLI: read `mythicinfinity/libritts_r` parquet shards of `train.clean.100` and `train.clean.360` with `huggingface_hub` + `pyarrow` (columns `id`, `speaker_id`, `audio`, `text_normalized`), measure `--per-reader` utterances per reader, keep every utterance of chosen readers up to the cap (longest first-in-file order), write the two TSVs; pitch from the measured utterances (torchaudio `detect_pitch_frequency`, median).
- [ ] **Step 4: Run** the tests – Expected: 5 passed. Then run the CLI in the background (expect hours on CPU; it resumes from a `progress.jsonl` cache in the scratchpad) – Expected: `readers.tsv` with ≥ 40 readers, hours in 20–30, both genders ≥ 40 %.
- [ ] **Step 5: Write `ATTRIBUTION.md`** (LibriTTS-R, Koizumi et al. 2023, CC BY 4.0, link to the dataset card; LibriVox readers public domain recordings) and commit TSVs + attribution: `feat(balaur): relaxed LibriTTS-R readers, measured`.

### Task 4: Fetch the chosen utterances

**Files:**
- Create: `balaur/fetch_selection.py`
- Test: `tests/balaur/test_fetch_selection.py`

**Interfaces:**
- Consumes: `utterances.tsv` (Task 3).
- Produces:
  - `fetch(utterances_tsv: str, out_dir: str, dev_share: float = 0.02) -> tuple[str, str]` – writes `out_dir/wav/<id>.wav` (written to `<id>.wav.part`, renamed when complete; existing `.wav` skipped) and `out_dir/train.jsonl`, `out_dir/dev.jsonl`, each line `{"id","audio_path","text","language_id":"en"}` (upstream's manifest format); returns both jsonl paths. Dev = every 50th utterance by id order, so the split is stable across reruns.
  - CLI: `python -m balaur.fetch_selection --selection data/selection/utterances.tsv --out /work/data`

- [ ] **Step 1: Write the failing tests** using a tiny parquet built in the test with two shards and a fake download function injected (`fetch(..., read_shard=fake)`): `test_writes_manifest`; `test_resume_skips_done` (second call reads no audio for finished ids); `test_part_file_not_in_manifest` (a leftover `.part` is rewritten, never listed); `test_dev_split_stable`.
- [ ] **Step 2: Run** `pytest tests/balaur/test_fetch_selection.py -v` – Expected: FAIL.
- [ ] **Step 3: Implement**, reading each needed shard once (`hf_hub_download` into `out_dir/cache`, deleted after its utterances are written).
- [ ] **Step 4: Run** – Expected: 4 passed.
- [ ] **Step 5: Commit** `feat(balaur): fetch chosen utterances into a training manifest`.

### Task 5: Training image and PC setup

**Files:**
- Create: `balaur/config/train_config_lyra_lora.json`, `balaur/config/data_config_lyra.json`, `balaur/triton_libcuda.py`, `balaur/Dockerfile`, `balaur/train.sh`, `setup-training.ps1`, `balaur/README.md`
- Modify: `NOTICE` (list `balaur/`, `setup-training.ps1`, `data/selection/`)
- Test: `tests/balaur/test_config.py`, `tests/balaur/test_triton_libcuda.py`

**Interfaces:**
- Consumes: Task 4 CLI; upstream `omnivoice.scripts.extract_audio_tokens`, `omnivoice.cli.train`.
- Produces:
  - Config: upstream LoRA config with `batch_tokens` 2048, `gradient_accumulation_steps` 4, `max_batch_size` 16, `steps` 4000, `save_steps` 500, `eval_steps` 500, `keep_last_n_checkpoints` -1, `num_workers` 2; data config points at `/work/data/tokens/{train,dev}/data.lst`.
  - `point_triton_at_libcuda() -> str | None` (same behaviour as RayBanClaude `omnivoice/server.py`; returns the path it set) and `python -m balaur.triton_libcuda` printing it.
  - `train.sh STAGE` with stages `fetch`, `tokenize`, `train`, `trial` (train with `steps` 50 and `save_steps` 50 into `/work/exp/trial`), `judge` (Task 6), `merge NAME CHECKPOINT` (upstream `merge_lora` to `/work/merged/NAME`).
  - `setup-training.ps1 [-Stage trial|full|judge|merge] [-Checkpoint N] [-Name lyra-relaxed]`: root `E:\Balaur\lyra-training`; clones or fast-forwards `https://github.com/Foolish-Phoenix/omni-voice-natural` into `src`; builds image `balaur-lyra-training`; stops `balaur-omnivoice` and checks `nvidia-smi` free memory ≥ 7000 MiB, else stops naming the container that holds the card; runs the container with `E:\Balaur\lyra-training` at `/work` and `E:\Balaur\omnivoice\data\voices` read-only at `/voices`; starts `balaur-omnivoice` again at the end.

- [ ] **Step 1: Write the failing tests** – `test_config_loads`: `TrainingConfig.from_json(...)` works, `use_lora` true, `batch_tokens * gradient_accumulation_steps == 8192`, `save_steps == 500`, `mixed_precision == "bf16"`, `attn_implementation == "sdpa"`; `test_libcuda_env_kept` (env already set → unchanged, returns it); `test_libcuda_symlink` (tmp dirs standing in for the WSL folders hold only `libcuda.so.1` → a `libcuda.so` link is made and its folder returned).
- [ ] **Step 2: Run** `pytest tests/balaur/test_config.py tests/balaur/test_triton_libcuda.py -v` – Expected: FAIL.
- [ ] **Step 3: Implement** the configs, `triton_libcuda.py` (folders as parameters with the WSL defaults), Dockerfile (`python:3.12-slim`, torch/torchaudio 2.8.0 cu128, gcc, `pip install -e .[lora]` plus `faster-whisper pyarrow huggingface_hub`), `train.sh` (exports `TRITON_LIBCUDA_PATH` from the helper, one GPU, `accelerate launch --num_processes 1`), `setup-training.ps1`, README (what each stage does, time and disk to expect, how to undo), NOTICE.
- [ ] **Step 4: Run** the tests – Expected: 3 passed; `bash -n balaur/train.sh` clean; `docker build -f balaur/Dockerfile .` succeeds in the cloud if Docker is available (else record that the PC build is the first build).
- [ ] **Step 5: Commit** `feat(balaur): LoRA training image and PC setup for 8 GB`. Push. The user runs `setup-training.ps1 -Stage trial` on the PC; its log must show `trainable params` and a `checkpoint-50`. If it runs out of memory: halve `batch_tokens`, double accumulation (ruling in the ledger).

### Task 6: Judge the checkpoints

**Files:**
- Create: `balaur/judge.py`, `balaur/passages.txt` (public-domain narration and dialogue paragraphs from Project Gutenberg texts, rich in small words, 6–8 paragraphs, source noted per paragraph)
- Test: `tests/balaur/test_judge.py`

**Interfaces:**
- Consumes: Task 1 measures, Task 2 `align`; upstream `OmniVoice.from_pretrained`, adapter loading as `omnivoice-infer --lora_adapter` does; upstream speaker-similarity model (`omnivoice/eval/speaker_similarity/sim.py`); faster-whisper `small.en`.
- Produces:
  - `Result = NamedTuple(name: str, share: float, gap: float, wpm: float, wer: float, similarity: float)`
  - `rank(base: Result, candidates: list[Result], top: int = 3) -> list[Result]` – gates: `wer <= base.wer + 0.02`, `similarity >= base.similarity - 0.03`, `150 <= wpm <= 170` or within 5 % of `base.wpm`; survivors sorted by `share + gap / base.gap * base.share` ascending (equal weight, scaled to the base); at most `top`.
  - CLI (`train.sh judge`): voice `lyra-ov` from `/voices` (`VoiceClonePrompt.load`), passages from `balaur/passages.txt` plus `/work/passages-private.txt` if present; renders base and every `checkpoint-*` with the server's settings (guidance 1.5, denoise off); writes `/work/judge/<name>/<n>.wav` and `/work/judge/report.md` (table of all results, gated ones marked, top 3 named).

- [ ] **Step 1: Write the failing tests** for `rank`: `test_gates_out_fast` (wpm 190 vs base 158), `test_gates_out_garbled` (wer +0.05), `test_gates_out_voice_drift` (similarity −0.06), `test_orders_by_lighter_words`, `test_top_three`, `test_none_pass_returns_empty`.
- [ ] **Step 2: Run** `pytest tests/balaur/test_judge.py -v` – Expected: FAIL.
- [ ] **Step 3: Implement `judge.py`** and the `judge` stage.
- [ ] **Step 4: Run** – Expected: 6 passed.
- [ ] **Step 5: Commit** `feat(balaur): judge checkpoints by small words, gaps, pace, errors, likeness`. Push. Send the user the TPE test passages (from the scratchpad, never committed) to save as `E:\Balaur\lyra-training\passages-private.txt`. After the full run and `-Stage judge`, the user listens to the top 2–3 in `E:\Balaur\lyra-training\judge` and picks one.

### Task 7: Serve the chosen adapter (RayBanClaude repo)

**Files:**
- Modify: `omnivoice/server.py`, `omnivoice-setup.ps1`, `channel/lib/constants.ts`, `channel/lib/book-voice.ts`, `channel/server.ts`, `docs/AUDIOBOOKS.md`, `STAND.md`
- Test: `channel/test/book-voice.test.ts`

**Interfaces:**
- Consumes: `/work/merged/<name>` from Task 5's `merge` stage.
- Produces:
  - `server.py`: `OMNIVOICE_MODEL` may name `/data/models/<name>`; the speech header becomes `denoise,model=<name>` (`<name>` = folder name, or `base` for the Hub model).
  - `omnivoice-setup.ps1 -Model <name>`: copies `E:\Balaur\lyra-training\merged\<name>` to `E:\Balaur\omnivoice\data\models\<name>` and sets `OMNIVOICE_MODEL` in the compose environment; without `-Model` it keeps the current one.
  - Channel: `BOOK_OMNIVOICE_MODEL` in `.env` (`omnivoiceConfig().model?: string`); `omnivoiceUpToDate(headers, model?)` also requires `model=<model>` when one is set, so books wait (retry every 10 min) instead of being voiced by the old model.

- [ ] **Step 1: Write the failing tests** – `omnivoiceUpToDate` true for `denoise,model=lyra-relaxed` with model `lyra-relaxed`; false for `denoise` alone with that model; true for `denoise` with no model set (today's behaviour); `omnivoiceConfig` reads `BOOK_OMNIVOICE_MODEL`, rejecting names outside `[a-z0-9-]{1,40}` (regex in `lib/patterns.ts` with examples and regex101 link).
- [ ] **Step 2: Run** `cd channel && bun test test/book-voice.test.ts` – Expected: the new tests FAIL.
- [ ] **Step 3: Implement** the channel change, `server.py` header, `omnivoice-setup.ps1 -Model`.
- [ ] **Step 4: Run** `cd channel && bun test` and `python -m py_compile omnivoice/server.py` – Expected: all pass, compile clean.
- [ ] **Step 5: Commit and push** `OmniVoice: serve a retrained Lyra model, books wait for it`; update `docs/AUDIOBOOKS.md` and STAND.md. Re-voicing what the old model read is a later `book-redo.json` request, once the user has heard the result.
