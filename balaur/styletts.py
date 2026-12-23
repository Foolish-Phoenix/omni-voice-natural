"""StyleTTS 2 for Balaur: loading a model (the LibriTTS base or one of ours), turning text into its phonemes, and
reading a paragraph in a voice taken from a clip.

StyleTTS 2 (yl4579/StyleTTS2, code MIT) is not a package: its repository is cloned into the image at a fixed commit
(balaur/styletts.Dockerfile) and put on the import path from here. Its pre-trained LibriTTS model asks that listeners
are told the speech is synthesized unless the voice's owner agreed – an AI-narrated audiobook says so anyway.

Text: espeak-ng (through phonemizer) with stress marks and punctuation kept; straight double quotes are turned into
curly ones (“ ”), which StyleTTS 2's symbol set has, so the model can learn how a reader moves into and out of a quote.
"""

import os
import re
import sys
from typing import Optional

import numpy as np

REPO = os.environ.get("STYLETTS_DIR", "/opt/StyleTTS2")
BASE_CONFIG = "Models/LibriTTS/config.yml"
BASE_CHECKPOINT = "Models/LibriTTS/epochs_2nd_00020.pth"
BASE_REPO_ID = "yl4579/StyleTTS2-LibriTTS"
RATE = 24000


def run_prefix(folder: str) -> str:
    """The label prefix of a training run folder: '' for the main run (run), 'long-' for run-long and so on, so two
    runs' readings never share a folder."""
    name = os.path.basename(os.path.normpath(folder))
    return name[len("run-"):] + "-" if name.startswith("run-") else ""

MEL_MEAN, MEL_STD = -4.0, 4.0
STYLE_DIM = 128
# PL-BERT reads at most 512 tokens; a paragraph longer than this is read sentence group by sentence group
MAX_TOKENS = 400
# The model adds a short pulse at the very end of every reading (its authors cut the last 50 samples)
END_PULSE = 50
# A trained decoder (taught on short crops) crackles a little longer at a reading's end than the base model's pulse:
# one whole frame (12.5 ms at a hop of 300) comes off, then the edges fade
END_FRAME = 300
FADE_IN_S = 0.005
FADE_OUT_S = 0.02
# The punctuation whose predicted length is a pause: read(pause=1.4) stretches only these, not the words
PAUSE_MARKS = ",.;:!?…—"
# Between two sentence groups of one paragraph: about a sentence's pause
GROUP_GAP_S = 0.45
# Reading settings from the authors' LibriTTS demo: how much of the predicted style is used over the clip's
ALPHA, BETA, DIFFUSION_STEPS, EMBEDDING_SCALE = 0.3, 0.7, 5, 1.0
TRIM_DB = 30

# Straight double quotes: one that opens follows a line start, a space or an opening bracket/dash; Libriheavy marks a
# quote reopening a paragraph as '" (the stray single quote is dropped)
# e.g. 'He said, "Go." '"Now," she said.' -> opens before Go and Now; regex101: https://regex101.com/?regex=%28%5E%7C%5B%5Cs%28%5C%5B%E2%80%94-%5D%29%27%3F%22&testString=He%20said%2C%20%22Go.%22%20%27%22Now%2C%22%20she%20said.&flavor=python
OPENING_QUOTE = re.compile(r"(^|[\s(\[—-])'?\"")
# Sentence ends, for splitting a long paragraph: 'One. “Two?” Three!' -> three sentences
# regex101: https://regex101.com/?regex=%28%3F%3C%3D%5B.%21%3F%E2%80%A6%5D%29%5Cs%2B%7C%28%3F%3C%3D%5B.%21%3F%E2%80%A6%5D%5B%E2%80%9D%22%27%5D%29%5Cs%2B&testString=One.%20%E2%80%9CTwo%3F%E2%80%9D%20Three%21&flavor=python
# Punctuation in a phoneme string, to stand as its own word as in the authors' demo (they used nltk's word_tokenize)
# e.g. 'hˈiː sˈɛd, “ɡˈoʊ.”' -> 'hˈiː sˈɛd , “ ɡˈoʊ . ”'; regex101: https://regex101.com/?regex=%5Cs%2A%28%5B%3B%3A%2C.%21%3F%C2%A1%C2%BF%E2%80%94%E2%80%A6%E2%80%9C%E2%80%9D%C2%AB%C2%BB%5D%29%5Cs%2A&testString=h%CB%88i%CB%90%20s%CB%88%C9%9Bd%2C%20%E2%80%9C%C9%A1%CB%88o%CA%8A.%E2%80%9D&flavor=python
PUNCTUATION = re.compile(r"\s*([;:,.!?¡¿—…“”«»])\s*")
SENTENCE_END = re.compile(r"""(?<=[.!?…])\s+|(?<=[.!?…][”"'])\s+""")


def curly_quotes(text: str) -> str:
    """Straight double quotes as curly ones: an opening one after a space or line start, every other one closing."""
    return OPENING_QUOTE.sub(lambda m: m.group(1) + "“", text).replace('"', "”")


def _repo() -> str:
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    return REPO


_phonemizer = None


def phonemes(text: str) -> str:
    """The phoneme string StyleTTS 2 reads (as in its LibriTTS demo: espeak, then punctuation split off the words)."""
    global _phonemizer
    import phonemizer

    if _phonemizer is None:
        _phonemizer = phonemizer.backend.EspeakBackend(language="en-us", preserve_punctuation=True,
                                                       with_stress=True)
    said = _phonemizer.phonemize([curly_quotes(text.strip())])[0]
    return " ".join(PUNCTUATION.sub(r" \1 ", said).split())


def tokens(phoneme_text: str) -> list:
    """Symbol ids; characters outside StyleTTS 2's symbol set are dropped quietly."""
    _repo()
    from text_utils import dicts

    return [dicts[c] for c in phoneme_text if c in dicts]


def pause_ids() -> set:
    """The symbol ids of the pause punctuation."""
    _repo()
    from text_utils import dicts

    return {dicts[c] for c in PAUSE_MARKS if c in dicts}


def stretch_pauses(frames: list, ids: list, marks: set, pause: float) -> list:
    """Each token's frame count, those of pause punctuation times pause (at least one frame each)."""
    return [max(1, round(n * pause)) if t in marks else n for n, t in zip(frames, ids)]


def base_files() -> tuple:
    """(config, checkpoint) of the pre-trained LibriTTS model, downloaded once into the Hugging Face cache."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(BASE_REPO_ID, BASE_CONFIG), hf_hub_download(BASE_REPO_ID, BASE_CHECKPOINT)


# The aligner checkpoint at the pinned commit keeps its optimizer state in a defaultdict, which PyTorch's safe loader
# cannot read at all. At image build it is loaded once the old way – only after its hash matches – and saved again
# with just its weights (python -m balaur.styletts --safe-aligner).
ALIGNER = "Utils/ASR/epoch_00080.pth"
ALIGNER_SHA256 = "fedd55a1234b0c56e1e8b509c74edf3a5e2f27106a66038a4a946047a775bd6c"


def safe_aligner() -> None:
    import hashlib

    import torch

    path = os.path.join(REPO, ALIGNER)
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    if digest != ALIGNER_SHA256:
        raise SystemExit(f"{path}: unexpected sha256 {digest} – not loading it")
    weights = torch.load(path, map_location="cpu", weights_only=False)["model"]
    torch.save({"model": weights}, path)
    print(f"{ALIGNER}: weights only now")


def SAFE_GLOBALS() -> list:
    """What StyleTTS 2's checkpoints (pinned repository, the authors' Hugging Face model, our own training's) pickle
    besides tensors, which PyTorch's safe loader refuses by default: exactly these are allowed, nothing else."""
    import collections

    import torch

    return [getattr, dict, collections.defaultdict, torch.optim.AdamW, torch.optim.lr_scheduler.OneCycleLR]


def _trusted_load():
    import torch

    return torch.serialization.safe_globals(SAFE_GLOBALS())


def build(config: dict):
    """StyleTTS 2's modules for a config, with its aligner, pitch model and PL-BERT from the repository."""
    with _trusted_load():
        return _build(config)


def _build(config: dict):
    repo = _repo()
    from models import build_model, load_ASR_models, load_F0_models
    from Utils.PLBERT.util import load_plbert
    from utils import recursive_munch

    aligner = load_ASR_models(os.path.join(repo, config["ASR_path"]), os.path.join(repo, config["ASR_config"]))
    pitch = load_F0_models(os.path.join(repo, config["F0_path"]))
    bert = load_plbert(os.path.join(repo, config["PLBERT_dir"]))
    return build_model(recursive_munch(config["model_params"]), aligner, pitch, bert)


def load_weights(model, checkpoint: str) -> None:
    """A checkpoint's weights into the modules it has (a DataParallel 'module.' prefix is taken off)."""
    import torch

    with _trusted_load():
        params = torch.load(checkpoint, map_location="cpu")["net"]
    for key in model:
        if key in params:
            state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in params[key].items()}
            model[key].load_state_dict(state, strict=False)


class Reader:
    """A loaded model that reads text in the voice of a clip."""

    def __init__(self, checkpoint: Optional[str] = None, config: Optional[str] = None, device: str = "cuda"):
        import torch
        import torchaudio
        import yaml

        _repo()
        from Modules.diffusion.sampler import ADPM2Sampler, DiffusionSampler, KarrasSchedule

        base_config, base_checkpoint = base_files()
        beside = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "config_balaur.yml") if checkpoint else ""
        with open(config or (beside if beside and os.path.exists(beside) else base_config)) as fh:
            self.config = yaml.safe_load(fh)
        self.device = device
        self.model = build(self.config)
        load_weights(self.model, checkpoint or base_checkpoint)
        for key in self.model:
            self.model[key].eval().to(device)
        self.sampler = DiffusionSampler(self.model.diffusion.diffusion, sampler=ADPM2Sampler(),
                                        sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0),
                                        clamp=False)
        self.to_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
        self.torch = torch

    def mel(self, audio: np.ndarray):
        torch = self.torch
        m = self.to_mel(torch.from_numpy(audio).float())
        return ((torch.log(1e-5 + m.unsqueeze(0)) - MEL_MEAN) / MEL_STD).to(self.device)

    def style(self, clip: str):
        """The voice and delivery of a clip (both halves of StyleTTS 2's style vector)."""
        import librosa

        audio, _ = librosa.load(clip, sr=RATE)
        audio, _ = librosa.effects.trim(audio, top_db=TRIM_DB)
        mel = self.mel(audio).unsqueeze(1)
        with self.torch.no_grad():
            return self.torch.cat([self.model.style_encoder(mel), self.model.predictor_encoder(mel)], dim=1)

    def _say(self, ids: list, ref_s, pause: float = 1.0) -> np.ndarray:
        torch, model = self.torch, self.model
        _repo()
        from Modules.slmadv import length_to_mask

        ids = torch.LongTensor([0] + ids).unsqueeze(0).to(self.device)
        lengths = torch.LongTensor([ids.shape[-1]]).to(self.device)
        mask = length_to_mask(lengths).to(self.device)
        with torch.no_grad():
            t_en = model.text_encoder(ids, lengths, mask)
            bert_dur = model.bert(ids, attention_mask=(~mask).int())
            d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
            s_pred = self.sampler(noise=torch.randn((1, 2 * STYLE_DIM)).unsqueeze(1).to(self.device),
                                  embedding=bert_dur, embedding_scale=EMBEDDING_SCALE, features=ref_s,
                                  num_steps=DIFFUSION_STEPS).squeeze(1)
            ref = ALPHA * s_pred[:, :STYLE_DIM] + (1 - ALPHA) * ref_s[:, :STYLE_DIM]
            s = BETA * s_pred[:, STYLE_DIM:] + (1 - BETA) * ref_s[:, STYLE_DIM:]
            d = model.predictor.text_encoder(d_en, s, lengths, mask)
            x, _ = model.predictor.lstm(d)
            frames = torch.round(torch.sigmoid(model.predictor.duration_proj(x)).sum(axis=-1).squeeze(0)).clamp(min=1)
            if pause != 1.0:
                stretched = stretch_pauses([int(n) for n in frames.tolist()], ids[0].tolist(), pause_ids(), pause)
                frames = torch.tensor(stretched, dtype=frames.dtype, device=frames.device)
            aln = torch.repeat_interleave(torch.eye(len(frames), device=self.device), frames.long(), dim=1)
            en = _shift(d.transpose(-1, -2) @ aln.unsqueeze(0))
            f0, n = model.predictor.F0Ntrain(en, s)
            asr = _shift(t_en @ aln.unsqueeze(0))
            out = model.decoder(asr, f0, n, ref)
        return clean_edges(out.squeeze().cpu().numpy())

    def read(self, text: str, ref_s, pause: float = 1.0) -> np.ndarray:
        """A paragraph; one that is too long for PL-BERT is read in sentence groups joined by a sentence pause."""
        groups, pieces = _groups(text), []
        for i, group in enumerate(groups):
            pieces.append(self._say(tokens(phonemes(group)), ref_s, pause))
            if i < len(groups) - 1:
                pieces.append(np.zeros(int(GROUP_GAP_S * pause * RATE), dtype=np.float32))
        return np.concatenate(pieces).astype(np.float32)


def clean_edges(audio: np.ndarray, rate: int = RATE) -> np.ndarray:
    """A reading without the decoder's last frame, faded in and out so neither edge clicks or crackles."""
    audio = np.array(audio[..., :-max(END_PULSE, END_FRAME)], dtype=np.float32)
    fade_in, fade_out = min(len(audio), int(rate * FADE_IN_S)), min(len(audio), int(rate * FADE_OUT_S))
    if fade_in:
        audio[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out:
        audio[-fade_out:] *= np.cos(np.linspace(0.0, np.pi / 2, fade_out, dtype=np.float32))
    return audio


def _shift(x):
    """The hifigan decoder expects its inputs one frame late (as in the authors' demo)."""
    import torch

    return torch.cat([x[:, :, :1], x[:, :, :-1]], dim=-1)


def _groups(text: str) -> list:
    """Sentences joined back up while their phonemes stay within MAX_TOKENS."""
    groups = []
    for sentence in SENTENCE_END.split(text.strip()):
        if groups and len(tokens(phonemes(groups[-1] + " " + sentence))) <= MAX_TOKENS:
            groups[-1] += " " + sentence
        else:
            groups.append(sentence)
    return groups


if __name__ == "__main__":
    if sys.argv[1:] == ["--safe-aligner"]:
        safe_aligner()
    else:
        raise SystemExit("usage: python -m balaur.styletts --safe-aligner")
