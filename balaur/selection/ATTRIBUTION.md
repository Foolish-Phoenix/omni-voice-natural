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
