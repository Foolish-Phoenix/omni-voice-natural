# Relaxed narration – retraining OmniVoice with LoRA (design)

## Why
Lyra reads audiobooks with OmniVoice. Every word comes out fully pronounced: "of", "as", "is", "to" get the same
careful weight as the words that matter, and words never run into each other. Real narrators – even in a studio –
say small words lightly and blend them into their neighbours ("want to" ≈ "wantta", sometimes "wanna"), with almost
no space between them. Speeding the model up shrinks every word, so it sounds rushed; changing the voice clip (seven
clips tried, studio narration and studio conversation) does not change it; Kokoro's plain reading (b1) was the only
render that sounded even partly natural. How words are said is learned, so the model has to learn it: a light
retraining (LoRA) on narration that already sounds that way.

## Goals
- Small words said lightly and blended into the word before or after; short gaps inside a phrase.
- The same overall pace as now (about 150–170 words a minute) – not faster, not rushed.
- Lyra still sounds like Lyra: her voice comes from the voice clip, as now; only the delivery changes.
- Every word still understood, names included ("Agatha" said right).
- Measured, not only heard: the same test passages before and after, with numbers for small-word length, gaps
  and mistakes.

## Non-goals
- Emotion or acting control (later, possibly through the existing quote ratings).
- A new voice, or a voice modelled on one narrator.
- Anything commercial: the OmniVoice weights are CC BY-NC – personal listening only.

## Anti-goals (a failure even if it "works")
- Slurred or mumbled speech, swallowed content words.
- Rushed pace.
- Noises, breaths or tails the current model does not make.
- Lyra drifting toward one particular narrator's voice.

## Approaches considered
- **A. Many relaxed audiobook narrators, picked by measurement (chosen by the user).** LibriTTS-R (LibriVox
  audiobooks, restored to studio-like quality, CC BY 4.0, ~585 h, ~2,400 readers). Measure every reader, keep only
  the ones whose small words are shortest and whose words run together most, at a normal pace. A style learnt from
  many voices does not pull Lyra toward any one of them.
- B. One narrator the user picks – strongest effect, but Lyra's voice drifts toward that person.
- C. The DailyTalk studio conversations – very blended, but chatty, not storytelling; two speakers only.
- Staying with Chatterbox instead (asked by the user): rejected – no official training code, the noise problems
  stay, and it fills 7 of the card's 8 GB just reading. OmniVoice ships LoRA training, is clean and small (0.6B),
  and its code is now in this repository.

## How it works

### 1. Pick the readers (in the cloud, no GPU needed)
- Read LibriTTS-R's `train.clean.100` and `train.clean.360` from Hugging Face (parquet), a sample of ~20
  utterances per reader.
- Time every word against the book text with a forced aligner (precise word edges; Whisper's timings are off by a
  few tenths – seen in the Whisper ear work).
- Per reader: **small-word share** (how long function words – the, a, of, to, as, is, in, on, and, at, for, it,
  that… – last compared with the reader's average syllable), **phrase gaps** (median silence between words inside a
  sentence), and **pace** (words a minute).
- Keep readers with a normal pace (about 140–185 wpm) and the lightest small words / smallest phrase gaps; both
  women and men (the style transfers; Lyra's voice comes from her clip). Target **~20–30 hours**.
- Output, committed here: the list of chosen utterance ids with each reader's numbers, and the CC BY 4.0
  attribution. **No audio is committed.**

### 2. Train on the PC (RTX 3060 Ti, 8 GB, Docker, everything on E:)
- A training image built from this repository (`setup-training.ps1`, like `omnivoice-setup.ps1`): it downloads only
  the chosen utterances to `E:\Balaur\lyra-training`, turns them into OmniVoice's audio tokens
  (`omnivoice.scripts.extract_audio_tokens`, Higgs audio tokenizer, on the card), and trains a LoRA adapter
  (`omnivoice.cli.train`, upstream's LoRA config).
- 8 GB settings: one GPU, `sdpa`, bf16, a smaller token budget per batch with gradient accumulation to keep the
  effective batch; checkpoints every 500 steps to E:. A short trial run first proves it fits.
- The reading service (`balaur-omnivoice`) is stopped while training runs – they don't fit on the card together.
- The Triton libcuda fix from the Balaur repo (`TRITON_LIBCUDA_PATH`) applies here too.

### 3. Judge each checkpoint
- Fixed test set: the Trailer Park Elves passages used so far (the "Chastity restored it" passage and the argument
  scene) plus a few plain narration paragraphs, read in Lyra's voice by the base model and by each checkpoint.
- Numbers: small-word share and phrase gaps (same measure as step 1), pace, mistakes (Whisper word error rate),
  voice likeness to Lyra's clip (upstream's speaker-similarity eval).
- The best two or three go to the user's ears; the user picks.

### 4. Use it
- The Balaur OmniVoice server loads the base model plus the chosen adapter (or a merged copy, upstream's
  `merge_lora`); its speech answer header names the adapter, so the channel can re-voice chapters made before it.

## Constraints
- Nothing on the PC's C: drive – images, data, checkpoints on E:.
- No voice clips, audio or weights in any repository; CC BY 4.0 attribution for LibriTTS-R kept with the list.
- Everything in English.
- Apache-2.0 for this code; every change from upstream listed in `NOTICE`.

## Open – needs the user
- This repository is private, so the PC can only fetch it with a GitHub sign-in. Either make it public (the code is
  Apache-2.0, no audio or weights are in it) or the setup script asks for a token.

## Left to the builder
- Exact thresholds for picking readers, the token budget and step count (from the trial run), the aligner, the
  number of test passages.
- Training time is unknown until the trial run; a first full run is expected to take hours, not days.

## Round 2 (2026-12-20)

Round 1's result (4,000 steps, eval loss 4.28 → 4.10): the user preferred step 4000 to the base by ear – pauses less
exaggerated – but small words were no lighter (share 0.750 vs base 0.720), some pauses still odd (colon pauses
0.38–0.40 s, a list comma 0.28 s, the others none), and final consonants uneven ("book" clear once, swallowed the
next time). The user asked for dialogue, expressive speech and plosives, and for book narration where characters
converse: a quote cut by a speech tag and picked up again mid-sentence, with the right pauses at the splits.

Decided: a fresh LoRA on top of round 1 merged in, 1,500 steps, on round 1's data plus LibriTTS-R lines with split or
tagged quotes (same relaxed readers' pace range, lighter half, ≤ 15 min each) and Expresso's improvised conversations
(natural styles; the narrator's own speaker ex02 twice over; transcribed with Whisper, fillers kept). Expression on
cue (instruct tags) is left out. The judge adds pause evenness, the split-quote pause (shown only) and the k/t/p
release spread, scored as shares of the base (round 1). Code: `balaur/pick_dialogue.py`, `balaur/expresso.py`,
`balaur/round2.py`, stages `round2 | judge2 | merge2`.
