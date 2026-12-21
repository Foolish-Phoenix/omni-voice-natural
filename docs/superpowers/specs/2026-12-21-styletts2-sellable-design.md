# StyleTTS 2 on sellable data, with a separate polishing sweep (2026-12-21)

## Why
The user wants a voice they can build a sellable app on, or sell the rights to. Lyra (OmniVoice weights, Expresso)
is non-commercial. Qwen3-TTS would need all training redone, and its own script trains one speaker and does not fit
8 GB at full size. The user chose StyleTTS 2: MIT code, a LibriTTS base model, natural pacing, and our round-1 data is
the same kind of data it was trained on.

## Goals
- Train only on data that can be sold: round 1 (LibriTTS-R, CC BY 4.0), round 2's book dialogue lines (LibriTTS-R),
  the fantasy set (Libriheavy labels Apache-2.0, LibriVox audio public domain). Never Expresso.
- Fit an RTX 3060 Ti (8 GB), with a trial that measures memory before the hours-long runs.
- Keep the SLM adversarial stage (what makes StyleTTS 2 sound natural) by running it on its own afterwards: the
  polishing sweep.

## Non-goals
- No app integration yet (the channel still uses OmniVoice for the user's own listening).
- No voice identity decision yet: the test uses bank readers (in the model's training data) and Qwen's designed
  voice (no real person).

## Approaches considered
1. The authors' fine-tuning with the SLM stage on – does not fit 8 GB (their run used four A100s).
2. Skip the SLM stage – fits, but the authors say quality is worse.
3. **Chosen: main training without the SLM stage, then a separate sweep.** The SLM step only updates PL-BERT, its
   projection, the prosody predictor and the style diffusion (train_finetune.py lines 531–534); the decoder is never
   updated by it. So the sweep freezes the decoder, text encoder, style encoders, aligner, pitch model and WavLM,
   recomputes the decoder and WavLM in the backward pass (gradient checkpointing), and uses short crops.
4. Rent a 24 GB card for the SLM stage – kept as the fallback if the sweep's trial does not fit.

## Decisions
- **Real side of the judge = the decoder's own reading of real timing** (y_rec_gt_pred), made once in `prepare` and
  saved. With a frozen decoder, raw recordings would let the judge learn the vocoder's fingerprint instead of timing;
  with the decoder on both sides, only timing and melody differ.
- **Anchors in every sweep step:** the main training's own duration, pitch, loudness and diffusion losses on the
  true values (weights 1, 20, 1, 1, 1), stepped before the SLM update – as in the authors' joint epochs.
- The authors' SLM settings: gradient scaling (threshold 5, ×0.01 for duration projection, LSTM and diffusion),
  sigma 1.5, judge head updated every 10 steps.
- 60 % of the 1,500 polish lines hold a quote.
- Text: espeak-ng IPA with stress and punctuation, straight double quotes turned into curly ones (StyleTTS 2's symbol
  set has “ ”; Libriheavy's `'"` reopening mark is read as an opening quote). Punctuation split off words as in the
  authors' demo (a regex instead of nltk).
- The authors' script is used, patched at run time with exact-match anchors (refuses to run if they change): a
  checkpoint every 500 steps, a trial stop with the card's memory peak, WavLM without gradients, device from env.
- Checkpoints load with PyTorch's safe loader and an explicit allowlist (getattr, dict, defaultdict, AdamW,
  OneCycleLR); the aligner checkpoint at the pinned commit is re-saved weights-only at image build after a sha256 check.

## Licences for a sellable product
- StyleTTS 2 code MIT; its pre-trained model asks that listeners are told the speech is synthetic unless the voice's
  owner agreed – an AI-narrated audiobook discloses that anyway; a fine-tune on it carries the same terms.
- espeak-ng and phonemizer are GPL-3: used to prepare data (no effect on the model) and to read; an app would call
  espeak-ng as a separate program (or a G2P producing the same IPA), never link it.
- WavLM (judge during training only) is not shipped.
- The voice itself: a sellable narrator needs a voice with rights – a designed voice, a hired narrator, or the user's
  own. Cloning a LibriVox reader is a risk even though their recordings are public domain.

## Left to the builder / open
- Epoch count (default 2) and polish steps (default 2,000) are starting points; the listening test decides.
- If a trial runs out of memory: BALAUR_STYLETTS_BATCH, BALAUR_STYLETTS_MAX_LEN, BALAUR_STYLETTS_MAX_SECONDS (main);
  BALAUR_POLISH_BATCH, BALAUR_POLISH_CROP (sweep).
