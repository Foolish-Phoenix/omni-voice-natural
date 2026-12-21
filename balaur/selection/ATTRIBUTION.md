# Attribution

The readers and utterances listed in this folder come from **LibriTTS-R**:

> Yuma Koizumi, Heiga Zen, Shigeki Karita, Yifan Ding, Kohei Yatabe, Nobuyuki Morioka,
> Michiel Bacchiani, Yu Zhang, Wei Han, Ankur Bapna. "LibriTTS-R: A Restored Multi-Speaker
> Text-to-Speech Corpus." Interspeech 2023.

- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Dataset card: https://huggingface.co/datasets/mythicinfinity/libritts_r
- The underlying recordings are LibriVox readings, which are in the public domain.

Only the lists (speaker ids, utterance ids, measures) are kept here; the audio is fetched
on the training machine and never committed.

How the readers were chosen: each train.clean reader's word timing was measured with
forced alignment (wav2vec2-base-960h) on up to 10 utterances. Readers at 140–185 words per
minute with the lightest small words and the shortest phrase gaps were kept, at most 30
minutes each, about 25 hours in all, with each gender at least 40 % of the hours
(`balaur/pick_readers.py`).

`dialogue.tsv` lists further LibriTTS-R lines (ids, batch, row group; no audio or text) whose text has a quote split
by a speech tag or followed by one, from readers at 140–185 words per minute, lighter half by small-word share, at
most 15 minutes each (`balaur/pick_dialogue.py`). Same licence.

Round 2 also trains on **Expresso** (Tu Anh Nguyen et al., "EXPRESSO: A Benchmark and Analysis of Discrete
Expressive Speech Resynthesis", Interspeech 2023), licence [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
– so a model trained with it is for personal, non-commercial listening. Nothing of Expresso is in this repository
except its speech-segment list (from textlesslib, MIT).

`fantasy.tsv` and `fantasy_books.tsv` list lines and books from **Libriheavy** (Wei Kang, Xiaoyu Yang, Zengwei Yao
et al., "Libriheavy: a 50,000 hours ASR corpus with punctuation casing and context", ICASSP 2024; labels
[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)), in the copy re-encoded from LibriVox's recordings by
mythicinfinity (https://huggingface.co/datasets/mythicinfinity/libriheavy). The recordings are LibriVox readings in
the **public domain**, so a model trained only on these and the LibriTTS-R lines may be sold (credit as above). Only
ids, files and row groups are kept here – no text or audio. How they were chosen: `balaur/pick_fantasy.py`.

The StyleTTS 2 route trains on the LibriTTS-R lines and the Libriheavy/LibriVox lines above only. It starts from
**StyleTTS 2** (Yinghao Aaron Li et al., "StyleTTS 2: Towards Human-Level Text-to-Speech through Style Diffusion and
Adversarial Training with Large Speech Language Models", NeurIPS 2023; code MIT, https://github.com/yl4579/StyleTTS2).
Its pre-trained LibriTTS model asks that listeners are told the speech is synthesized unless the voice's owner agreed.
Text is turned into phonemes with espeak-ng through phonemizer (both GPL-3) while preparing data and reading; they
are tools, not part of the model. An app would run espeak-ng as a separate program.
