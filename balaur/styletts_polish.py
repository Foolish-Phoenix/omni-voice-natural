"""The polishing sweep: StyleTTS 2's SLM adversarial stage run on its own after the main training, small enough for
an 8 GB card.

In the authors' training this stage runs inside every step, next to everything else, and needs a large card. What it
changes is only the reading's timing and melody – the sentence model (PL-BERT and its projection), the prosody
predictor (word lengths, pauses, pitch and loudness) and the style diffusion – while a WavLM speech model judges
whether the result sounds like real speech. The voice's sound (the decoder) is never changed by it. So:

1. prepare (no training, little memory): for a sample of training lines, the trained model's own decoder reads the
   real recording's timing, pitch and loudness back (what the authors call y_rec_gt_pred), and that audio is saved
   with the line's true durations, pitch, loudness and style. Real and fake then share the same decoder: the only
   thing the judge can tell them apart by is the timing and melody – exactly what is being polished.
2. sweep: only the timing/melody modules and the judge's small head are trained. The decoder and WavLM are frozen
   and recomputed in the backward pass instead of kept (gradient checkpointing); crops are short. Each step also
   keeps the true durations, pitch and loudness as anchors (the main training's own losses), so the timing cannot
   drift into oddities just to please the judge.

    python -m balaur.styletts_polish prepare --checkpoint RUN/epoch_2nd_00001.pth --data DATA --out POLISH
    python -m balaur.styletts_polish sweep --checkpoint RUN/epoch_2nd_00001.pth --out POLISH [--trial]

The sweep saves polish_XXXXX.pth (the same format as training checkpoints: the listening test and the reader load it)
and carries on from the newest one when run again.
"""

import argparse
import glob
import json
import os
import random
import shutil

import numpy as np

from balaur import styletts

PREPARE_LINES = 1500
QUOTED_SHARE = 0.6          # most prepared lines hold a quote – the sweep is mostly about reading them
STEPS = 2000
SAVE_EVERY = 250
TRIAL_STEPS = 20
BATCH = int(os.environ.get("BALAUR_POLISH_BATCH", "4"))
# Crop of the judged reading, in mel frames of 12.5 ms (the authors: 400-500 on a large card)
CROP_FRAMES = int(os.environ.get("BALAUR_POLISH_CROP", "240"))
DISC_EVERY = 10             # the judge's head is updated every this many steps (the authors: 10-20)
LR, BERT_LR, DISC_LR = 2e-5, 5e-6, 1e-4
# The authors' SLM settings (Configs/config_ft.yml slmadv_params)
SIG, THRESH, SCALE = 1.5, 5.0, 0.01
# The main training's weights for the anchors (lambda_dur, lambda_ce, lambda_F0, lambda_norm, lambda_diff)
W_DUR, W_CE, W_F0, W_NORM, W_DIFF = 1.0, 20.0, 1.0, 1.0, 1.0
TRAINED = ("bert", "bert_encoder", "predictor", "diffusion")
PAD_SAMPLES = 5000          # the dataset pads every recording with this much silence on both sides
SEED = 1234


def pick_lines(rows: list, count: int = PREPARE_LINES, quoted_share: float = QUOTED_SHARE, seed: int = SEED) -> list:
    """count training rows, quoted_share of them with a quote (“) when there are enough, the rest without."""
    rng = random.Random(seed)
    quoted = [r for r in rows if "“" in r.split("|")[1]]
    plain = [r for r in rows if "“" not in r.split("|")[1]]
    rng.shuffle(quoted)
    rng.shuffle(plain)
    take_q = min(len(quoted), round(count * quoted_share))
    chosen = quoted[:take_q] + plain[:count - take_q]
    return chosen + quoted[take_q:take_q + count - len(chosen)]


def durations_to_attention(durations: np.ndarray):
    """A hard alignment (tokens x frames) from each token's frame count."""
    import torch

    d = torch.as_tensor(durations, dtype=torch.long)
    return torch.repeat_interleave(torch.eye(len(d)), d, dim=1)


def scaled_gradients(norm_of_predictor: float) -> float:
    """The authors' scaling: all SLM gradients shrink to unit norm when the predictor's exceeds THRESH."""
    return 1.0 / norm_of_predictor if norm_of_predictor > THRESH else 1.0


def run_config(checkpoint: str) -> str:
    """The config saved beside a checkpoint (the training run's, with its estimated diffusion spread), else the
    LibriTTS model's."""
    beside = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "config_balaur.yml")
    return beside if os.path.exists(beside) else styletts.base_files()[0]


def _model(weights: str, device: str, config_from: str):
    import yaml

    with open(run_config(config_from)) as fh:
        config = yaml.safe_load(fh)
    model = styletts.build(config)
    styletts.load_weights(model, weights)
    for key in model:
        model[key].to(device).eval()
    return model, config


def prepare(checkpoint: str, data: str, out: str, device: str = "cuda", count: int = PREPARE_LINES) -> int:
    import soundfile as sf
    import torch

    styletts._repo()
    from meldataset import preprocess
    from utils import length_to_mask, log_norm, mask_from_lens, maximum_path

    cache = os.path.join(out, "cache")
    os.makedirs(cache, exist_ok=True)
    with open(os.path.join(data, "train_list.txt"), encoding="utf-8") as fh:
        rows = [r for r in fh.read().splitlines() if r]
    shutil.copy(run_config(checkpoint), os.path.join(out, "config_balaur.yml"))
    model, _ = _model(checkpoint, device, checkpoint)
    n_down = model.text_aligner.n_down
    index, made = [], 0
    for i, row in enumerate(pick_lines(rows, count)):
        wav_path, ps, speaker = row.split("|")
        name = f"{i:05d}"
        index.append({"name": name, "speaker": speaker, "quoted": "“" in ps})
        target = os.path.join(cache, name + ".pt")
        if os.path.exists(target):
            continue
        wave, _ = sf.read(wav_path, dtype="float32")
        wave = np.concatenate([np.zeros(PAD_SAMPLES), wave, np.zeros(PAD_SAMPLES)]).astype(np.float32)
        mel = preprocess(wave).squeeze(0)
        mel = mel[:, :mel.size(1) - mel.size(1) % 2].unsqueeze(0).to(device)
        ids = torch.LongTensor([0] + styletts.tokens(ps) + [0]).unsqueeze(0).to(device)
        lengths = torch.LongTensor([ids.size(1)]).to(device)
        mel_len = torch.LongTensor([mel.size(2)]).to(device)
        with torch.no_grad():
            mask = length_to_mask(mel_len // (2 ** n_down)).to(device)
            text_mask = length_to_mask(lengths).to(device)
            _, _, attn = model.text_aligner(mel, mask, ids)
            attn = attn.transpose(-1, -2)[..., 1:].transpose(-1, -2)
            mono = maximum_path(attn, mask_from_lens(attn, lengths, mel_len // (2 ** n_down)))
            t_en = model.text_encoder(ids, lengths, text_mask)
            asr = t_en @ mono
            s_ac = model.style_encoder(mel.unsqueeze(1))
            s_pr = model.predictor_encoder(mel.unsqueeze(1))
            f0, _, _ = model.pitch_extractor(mel.unsqueeze(1))
            f0 = f0.reshape(1, -1)  # the pitch model squeezes a batch of one down to a single track
            energy = log_norm(mel.unsqueeze(1)).reshape(1, -1)
            recon = model.decoder(asr, f0, energy, s_ac).squeeze()
        torch.save({"tokens": ids.squeeze(0).cpu().short(), "durations": mono.squeeze(0).sum(-1).cpu().short(),
                    "f0": f0.squeeze(0).cpu().half(), "energy": energy.squeeze(0).cpu().half(),
                    "style": torch.cat([s_ac, s_pr], dim=1).squeeze(0).cpu(), "recon": recon.cpu().half()}, target)
        made += 1
        if made % 50 == 0:
            print(f"prepared {made} lines", flush=True)
    with open(os.path.join(out, "index.json"), "w") as fh:
        json.dump(index, fh)
    print(f"Polish data: {len(index)} lines ({sum(e['quoted'] for e in index)} with a quote), {made} new", flush=True)
    return len(index)


class Checkpointed:
    """Calls a frozen module through torch.utils.checkpoint: its activations are recomputed in the backward pass
    instead of kept, so only its inputs stay on the card."""

    def __init__(self, module):
        self.module = module

    def __call__(self, *args):
        from torch.utils.checkpoint import checkpoint

        return checkpoint(self.module, *args, use_reentrant=False)


def _batch(cache: str, entries: list, by_speaker: dict, device: str, rng: random.Random) -> dict:
    import torch

    items = [torch.load(os.path.join(cache, e["name"] + ".pt")) for e in entries]
    refs = [torch.load(os.path.join(cache, rng.choice(by_speaker[e["speaker"]]) + ".pt"))["style"] for e in entries]
    t_max = max(len(it["tokens"]) for it in items)
    texts = torch.zeros(len(items), t_max, dtype=torch.long)
    for b, it in enumerate(items):
        texts[b, :len(it["tokens"])] = it["tokens"].long()
    return {"items": items, "texts": texts.to(device),
            "lengths": torch.LongTensor([len(it["tokens"]) for it in items]).to(device),
            "style": torch.stack([it["style"] for it in items]).to(device),
            "ref": torch.stack(refs).to(device)}


def _anchors(model, batch: dict, device: str, crop: int):
    """The main training's own losses for the trained modules, on the true durations, pitch and loudness."""
    import torch
    import torch.nn.functional as F

    styletts._repo()
    from utils import length_to_mask

    texts, lengths, s_trg = batch["texts"], batch["lengths"], batch["style"]
    text_mask = length_to_mask(lengths).to(device)
    bert_dur = model.bert(texts, attention_mask=(~text_mask).int())
    d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
    frames = [int(it["durations"].long().sum()) for it in batch["items"]]
    attn = torch.zeros(len(frames), texts.size(1), max(frames), device=device)
    for b, it in enumerate(batch["items"]):
        a = durations_to_attention(it["durations"].numpy())
        attn[b, :a.size(0), :a.size(1)] = a
    s_dur = s_trg[:, styletts.STYLE_DIM:]
    d, p = model.predictor(d_en, s_dur, lengths, attn, text_mask)
    loss_dur, loss_ce = 0.0, 0.0
    for b, it in enumerate(batch["items"]):
        n = int(lengths[b])
        target = it["durations"].long().to(device)[:n]
        logits = d[b, :n, :]
        trg = (torch.arange(logits.size(1), device=device).unsqueeze(0) < target.unsqueeze(1)).float()
        loss_dur = loss_dur + F.l1_loss(torch.sigmoid(logits).sum(axis=1)[1:n - 1], target[1:n - 1].float())
        loss_ce = loss_ce + F.binary_cross_entropy_with_logits(logits.flatten(), trg.flatten())
    loss_dur, loss_ce = loss_dur / len(frames), loss_ce / len(frames)
    # pitch and loudness on a common crop (the predictor's frames are half the pitch track's)
    half = min(min(frames), crop // 2)
    starts = [random.randint(0, f - half) for f in frames]
    p_crop = torch.stack([p[b, :, s:s + half] for b, s in enumerate(starts)])
    f0_real = torch.stack([it["f0"].float()[2 * s:2 * (s + half)] for it, s in zip(batch["items"], starts)]).to(device)
    n_real = torch.stack([it["energy"].float()[2 * s:2 * (s + half)] for it, s in zip(batch["items"], starts)]).to(device)
    f0_fake, n_fake = model.predictor.F0Ntrain(p_crop, s_dur)
    loss_f0 = F.smooth_l1_loss(f0_real, f0_fake) / 10
    loss_norm = F.smooth_l1_loss(n_real, n_fake)
    loss_diff = model.diffusion(s_trg.unsqueeze(1), embedding=bert_dur, features=batch["ref"]).mean()
    total = W_DUR * loss_dur + W_CE * loss_ce + W_F0 * loss_f0 + W_NORM * loss_norm + W_DIFF * loss_diff
    return total, {"dur": round(float(loss_dur.detach()), 3), "f0": round(float(loss_f0.detach()), 3),
                   "diff": round(float(loss_diff.detach()), 3)}


def _reading(model, sampler, decoder, batch: dict, device: str, crop: int):
    """The model reads the batch's lines with its own timing and melody (the authors' differentiable duration
    modelling, Modules/slmadv.py); a crop of each reading as audio, or None when the lines are too short."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    styletts._repo()
    from utils import length_to_mask

    texts, lengths = batch["texts"], batch["lengths"]
    text_mask = length_to_mask(lengths).to(device)
    bert_dur = model.bert(texts, attention_mask=(~text_mask).int())
    d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
    if random.random() < 0.5:
        s_preds = batch["style"]
    else:
        s_preds = sampler(noise=torch.randn_like(batch["style"]).unsqueeze(1), embedding=bert_dur,
                          embedding_scale=1, features=batch["ref"], embedding_mask_proba=0.1,
                          num_steps=np.random.randint(3, 5)).squeeze(1)
    s_dur, s = s_preds[:, styletts.STYLE_DIM:], s_preds[:, :styletts.STYLE_DIM]
    noise = torch.randn(lengths.shape[0], int(lengths.max()), 2, device=device)
    d, _ = model.predictor(d_en, s_dur, lengths, noise, text_mask)
    attn_preds, out_lengths = [], []
    for pred, n in zip(d, lengths):
        logits = pred[:int(n), :]
        dur = torch.sigmoid(logits).sum(axis=-1)
        total = int(torch.round(torch.sigmoid(logits).sum()).item())
        t = torch.arange(0, total, device=device).unsqueeze(0).expand(len(logits), total)
        loc = torch.cumsum(dur, dim=0) - dur / 2
        h = torch.exp(-0.5 * torch.square(t - (total - loc.unsqueeze(-1))) / SIG ** 2)
        out = F.conv1d(logits.unsqueeze(0), h.unsqueeze(1), padding=h.shape[-1] - 1, groups=int(n))[..., :total]
        attn_preds.append(F.softmax(out.squeeze(), dim=0))
        out_lengths.append(total)
    half = crop // 2
    keep = [b for b, n in enumerate(out_lengths) if n > half]
    if len(keep) < 2:
        return None
    with torch.no_grad():
        t_en = model.text_encoder(texts, lengths, text_mask)
    s2s = torch.zeros(len(out_lengths), int(lengths.max()), max(out_lengths), device=device)
    for b, (a, n) in enumerate(zip(attn_preds, out_lengths)):
        s2s[b, :int(lengths[b]), :n] = a
    asr = t_en @ s2s
    _, p_pred = model.predictor(d_en, s_dur, lengths, s2s, text_mask)
    starts = {b: random.randint(0, out_lengths[b] - half) for b in keep}
    en = torch.stack([asr[b, :, starts[b]:starts[b] + half] for b in keep])
    p_en = torch.stack([p_pred[b, :, starts[b]:starts[b] + half] for b in keep])
    sp = s_preds[keep]
    f0_fake, n_fake = model.predictor.F0Ntrain(p_en, sp[:, styletts.STYLE_DIM:])
    return decoder(en, f0_fake, n_fake, sp[:, :styletts.STYLE_DIM]).squeeze(1)


def _real_crops(batch: dict, samples: int, device: str):
    import torch

    crops = []
    for it in batch["items"]:
        recon = it["recon"].float()
        if recon.numel() > samples:
            start = random.randint(0, recon.numel() - samples)
            crops.append(recon[start:start + samples])
    return torch.stack(crops).to(device) if len(crops) >= 2 else None


def _norm(params) -> float:
    return sum(float(p.grad.detach().norm(2)) ** 2 for p in params if p.grad is not None) ** 0.5


def sweep(checkpoint: str, out: str, device: str = "cuda", steps: int = STEPS, trial: bool = False) -> str:
    import torch

    styletts._repo()
    from losses import WavLMLoss
    from Modules.diffusion.sampler import ADPM2Sampler, DiffusionSampler, KarrasSchedule

    cache = os.path.join(out, "cache")
    with open(os.path.join(out, "index.json")) as fh:
        index = json.load(fh)
    by_speaker = {}
    for e in index:
        by_speaker.setdefault(e["speaker"], []).append(e["name"])
    saved = sorted(glob.glob(os.path.join(out, "polish_*.pth")))
    start_from = saved[-1] if saved and not trial else checkpoint
    model, config = _model(start_from, device, checkpoint)
    for key in model:
        for p in model[key].parameters():
            p.requires_grad_(key in TRAINED or key == "wd")
    for key in ("bert", "bert_encoder", "predictor"):
        model[key].train()
    slm = config["model_params"]["slm"]
    wl = WavLMLoss(slm["model"], model.wd, styletts.RATE, slm["sr"]).to(device)
    wl.wavlm.eval()
    for p in wl.wavlm.parameters():
        p.requires_grad_(False)
    wavlm = wl.wavlm
    checkpointed_wavlm = Checkpointed(lambda x: torch.stack(wavlm(input_values=x, output_hidden_states=True)
                                                            .hidden_states, dim=1))
    decoder = Checkpointed(model.decoder)
    sampler = DiffusionSampler(model.diffusion.diffusion, sampler=ADPM2Sampler(),
                               sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0), clamp=False)
    gen_params = {k: [p for p in model[k].parameters()] for k in TRAINED}
    opt = {k: torch.optim.AdamW(v, lr=BERT_LR if k == "bert" else LR, weight_decay=0.01) for k, v in gen_params.items()}
    opt["wd"] = torch.optim.AdamW(model.wd.parameters(), lr=DISC_LR, weight_decay=1e-4)
    first = 0
    if start_from != checkpoint:
        state = torch.load(start_from, map_location="cpu", weights_only=False)
        first = state.get("polish_step", 0)
        for k, o in opt.items():
            if k in state.get("polish_optimizers", {}):
                o.load_state_dict(state["polish_optimizers"][k])
        print(f"Carrying on from {os.path.basename(start_from)} (step {first})", flush=True)
    rng = random.Random(SEED + first)
    order = sorted(index, key=lambda e: -os.path.getsize(os.path.join(cache, e["name"] + ".pt"))) if trial else index
    last = TRIAL_STEPS if trial else steps
    crop = CROP_FRAMES
    samples = crop * 300
    for step in range(first + 1, last + 1):
        entries = order[(step - 1) * BATCH % len(order):][:BATCH] if trial else rng.sample(index, BATCH)
        if len(entries) < 2:
            entries = rng.sample(index, BATCH)
        batch = _batch(cache, entries, by_speaker, device, rng)

        # 1. anchors: the true durations, pitch and loudness
        for o in opt.values():
            o.zero_grad()
        anchor, parts = _anchors(model, batch, device, crop)
        anchor.backward()
        for k in TRAINED:
            opt[k].step()

        # 2. the judge's verdict on the model's own reading (gradients through the frozen decoder and WavLM)
        for o in opt.values():
            o.zero_grad()
        fake = _reading(model, sampler, decoder, batch, device, crop)
        gen = None
        if fake is not None:
            features = checkpointed_wavlm(wl.resample(fake))
            gen = torch.mean((1 - model.wd(features.transpose(-1, -2).flatten(start_dim=1, end_dim=2))) ** 2)
            gen.backward()
            factor = scaled_gradients(_norm(gen_params["predictor"]))
            for k in TRAINED:
                for p in gen_params[k]:
                    if p.grad is not None:
                        p.grad *= factor
            for module in (model.predictor.duration_proj, model.predictor.lstm, model.diffusion):
                for p in module.parameters():
                    if p.grad is not None:
                        p.grad *= SCALE
            for k in TRAINED:
                opt[k].step()

            # 3. the judge's head learns from the decoder's own reading of real timing vs the model's
            if step % DISC_EVERY == 0:
                real = _real_crops(batch, fake.size(-1), device)
                if real is not None:
                    opt["wd"].zero_grad()
                    wl.discriminator(real, fake.detach()).mean().backward()
                    opt["wd"].step()
        if step % 10 == 0 or trial:
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
            print(f"step {step}: anchors {parts}, judge {float(gen) if gen is not None else '-'}, "
                  f"card peak {peak:.2f} GB", flush=True)
        if not trial and (step % SAVE_EVERY == 0 or step == last):
            _save(model, opt, step, os.path.join(out, f"polish_{step:05d}.pth"))
    if trial:
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
        print(f"Trial done: {TRIAL_STEPS} steps on the longest lines, card memory peak {peak:.2f} GB", flush=True)
        return ""
    return os.path.join(out, f"polish_{last:05d}.pth")


def _save(model, opt: dict, step: int, path: str) -> None:
    import torch

    state = {"net": {k: model[k].state_dict() for k in model}, "polish_step": step,
             "polish_optimizers": {k: o.state_dict() for k, o in opt.items()}}
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"Saved {os.path.basename(path)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "sweep"])
    ap.add_argument("--checkpoint", required=True, help="the main training's checkpoint to polish")
    ap.add_argument("--data", default="/work/styletts/data")
    ap.add_argument("--out", default="/work/styletts/polish")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--lines", type=int, default=PREPARE_LINES)
    ap.add_argument("--trial", action="store_true", help="a few steps on the longest lines; prints the memory peak")
    args = ap.parse_args()
    import torch

    torch.serialization.add_safe_globals(styletts.SAFE_GLOBALS())
    if args.step == "prepare":
        prepare(args.checkpoint, args.data, args.out, args.device, args.lines)
    else:
        sweep(args.checkpoint, args.out, args.device, args.steps, args.trial)


if __name__ == "__main__":
    main()
