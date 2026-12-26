"""velvet's LoRA (the user, 2026-12-26: her narration is robotic; fine-tune Qwen). Qwen's own fine-tuning script
(QwenLM/Qwen3-TTS finetuning/sft_12hz.py, Apache-2.0) with its loss and data layout, but LoRA in place of training
every weight: the 1.7B model and its optimizer would need about 20 GB, the 3060 Ti has 8.

It teaches the Base model velvet from her best readings (balaur/velvet_data.py), in the layout of a clone from her
speaker embedding alone - no reference recording to copy, the manner the copying lost is learned instead. The reader
uses it for her narration only (character voices clone with the add-on switched off).

    python -m balaur.velvet_train --data /work/velvet-data/train.jsonl --out /work/velvet-train [--trial]

  epoch-<n>/adapter.safetensors, adapter.json   the add-on after each epoch
  epoch-<n>/<passage>.wav                       held-out passages read with it, to judge by ear (also on Drive)
--trial: STEPS_TRIAL steps, then the card's memory peak (to send Claude) - nothing saved.
"""

import argparse
import json
import os

LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LR = 1e-4               # LoRA learns at a far higher rate than full training (Qwen's examples: 2e-6 to 2e-5)
EPOCHS = 4
ACCUMULATE = 8          # lines per optimizer step (one line at a time fits the card)
SUB_TALKER_WEIGHT = 0.3     # Qwen's own weighting of the code predictor's loss
CLIP = 1.0
STEPS_TRIAL = 20
SEED = 2468
# What each checkpoint reads for the user (never in the training data: velvet_data.HELD_OUT)
PASSAGES = {
    "lantern": ("The lantern had nearly burned out. She sat a while longer anyway, listening to the rain against the "
                "shutters, and let the last of the warmth settle over her."),
    "hearth": ("He found her by the fire, a book open in her lap. \u201cYou should sleep,\u201d he said softly. She "
               "smiled without looking up. \u201cIn a little while.\u201d"),
    "shore": ("The tide was coming in. She walked along the edge of it with her shoes in one hand, and wondered when "
              "she had last felt this calm. Had it been years?"),
}
# The layout the training uses: a clone from the speaker embedding alone, the language left to the model (Qwen's
# training puts no language tag in), so the reader asks the same way
LANGUAGE = "Auto"


def lora_config():
    from peft import LoraConfig

    return LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, target_modules=list(TARGETS),
                      bias="none")


def adapter_meta() -> dict:
    return {"rank": LORA_RANK, "alpha": LORA_ALPHA, "targets": list(TARGETS), "language": LANGUAGE}


def add_lora(talker):
    """LoRA layers put into the talker (and its code predictor) in place; only they learn."""
    from peft import inject_adapter_in_model

    for p in talker.parameters():
        p.requires_grad_(False)
    inject_adapter_in_model(lora_config(), talker)
    trainable = [p for n, p in talker.named_parameters() if "lora_" in n]
    for p in trainable:
        p.requires_grad_(True)
    return trainable


def loss_of(model, batch, speaker_embedding):
    """Qwen's sft_12hz.py step: the talker's loss on the first codebook plus SUB_TALKER_WEIGHT of the code
    predictor's on the rest, with velvet's speaker embedding in the speaker slot."""
    import torch

    dev = model.device
    input_ids = batch["input_ids"].to(dev)
    codec_ids = batch["codec_ids"].to(dev)
    text_mask = batch["text_embedding_mask"].to(dev)
    codec_emb_mask = batch["codec_embedding_mask"].to(dev)
    attention_mask = batch["attention_mask"].to(dev)
    labels = batch["codec_0_labels"].to(dev)
    codec_mask = batch["codec_mask"].to(dev)
    # projected as the model does when it reads (Qwen's script leaves the projection out - it only runs because the
    # 1.7B model's sizes happen to match - and trains on embeddings the reading never sees)
    text_emb = model.talker.text_projection(model.talker.model.text_embedding(input_ids[:, :, 0])) * text_mask
    codec_emb = model.talker.model.codec_embedding(input_ids[:, :, 1]) * codec_emb_mask
    codec_emb[:, 6, :] = speaker_embedding
    embeds = text_emb + codec_emb
    for i in range(1, 16):
        embeds = embeds + model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i]) \
            * codec_mask.unsqueeze(-1)
    # aligned as the model reads (measured 2026-12-26 on the model's own reading, laid out by the dataset): the loss
    # shifts the labels by one itself, so they go in unshifted (Qwen's script shifts them again and trains her to
    # guess two steps ahead: loss 10.4 on its own reading, 0.56 aligned), and the code predictor gets the hidden state
    # of the step that chose the frame's first code, as when reading (sub-talker loss 3.3, not 5.8)
    out = model.talker(inputs_embeds=embeds[:, :-1, :], attention_mask=attention_mask[:, :-1],
                       labels=labels[:, :-1], output_hidden_states=True)
    hidden = out.hidden_states[0][-1][codec_mask[:, 1:]]
    _, sub_loss = model.talker.forward_sub_talker_finetune(codec_ids[codec_mask], hidden)
    return out.loss + SUB_TALKER_WEIGHT * sub_loss if sub_loss is not None else out.loss + torch.zeros(())


def save_adapter(talker, folder: str) -> None:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    os.makedirs(folder, exist_ok=True)
    state = {k: v.detach().to("cpu").contiguous() for k, v in get_peft_model_state_dict(talker).items()}
    save_file(state, os.path.join(folder, "adapter.safetensors"))
    with open(os.path.join(folder, "adapter.json"), "w", encoding="utf-8") as fh:
        json.dump(adapter_meta(), fh, indent=2)


def main() -> None:
    import random

    import soundfile as sf
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoConfig

    from balaur import listening
    from balaur.qwen_ft_dataset import TTSDataset
    from balaur.velvet_clip import BASE

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/work/velvet-data/train.jsonl")
    ap.add_argument("--out", default="/work/velvet-train")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    from qwen_tts import Qwen3TTSModel

    random.seed(SEED)
    torch.manual_seed(SEED)
    tts = Qwen3TTSModel.from_pretrained(BASE, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    model = tts.model
    config = AutoConfig.from_pretrained(BASE)
    with open(args.data, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if not rows:
        raise SystemExit(f"No lines in {args.data} - run -Stage velvet-data first")
    data = TTSDataset(rows, tts.processor, config)
    loader = DataLoader(data, batch_size=1, shuffle=True, collate_fn=data.collate_fn)
    with torch.no_grad():
        first = data.collate_fn([data[0]])
        speaker = model.speaker_encoder(first["ref_mels"].to(model.device).to(model.dtype)).detach()
    trainable = add_lora(model.talker)
    if hasattr(model.talker, "gradient_checkpointing_enable"):
        # non-reentrant: the frozen embeddings feed it, and the LoRA layers inside must still get their gradients
        model.talker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)
    print(f"{len(rows)} lines, {sum(p.numel() for p in trainable) / 1e6:.1f} M parameters learning", flush=True)
    torch.cuda.reset_peak_memory_stats()
    prompt = tts.create_voice_clone_prompt(ref_audio=rows[0]["ref_audio"], x_vector_only_mode=True)
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for n, batch in enumerate(loader, 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_of(model, batch, speaker) / ACCUMULATE
            loss.backward()
            total, count = total + loss.item() * ACCUMULATE, count + 1
            if n % ACCUMULATE == 0 or n == len(loader):
                torch.nn.utils.clip_grad_norm_(trainable, CLIP)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    print(f"Epoch {epoch} | step {step} | loss {total / count:.4f}", flush=True)
            if args.trial and n >= STEPS_TRIAL * ACCUMULATE:
                peak = torch.cuda.max_memory_allocated() / 2 ** 20
                print(f"Trial done: {n} lines, loss {total / count:.4f}, card memory peak {peak:.0f} MiB", flush=True)
                return
        folder = os.path.join(args.out, f"epoch-{epoch}")
        save_adapter(model.talker, folder)
        model.eval()
        with torch.inference_mode():
            for name, text in PASSAGES.items():
                torch.manual_seed(SEED)
                wavs, rate = tts.generate_voice_clone(text=text, language=LANGUAGE, voice_clone_prompt=prompt,
                                                      temperature=1.2)
                audio = listening.trim(wavs[0].astype("float32").squeeze(), rate)
                sf.write(os.path.join(folder, f"{name}.wav"), audio, rate)
        print(f"Epoch {epoch} saved, loss {total / max(count, 1):.4f} - listen in {folder}", flush=True)
    print(f"Done - pick the epoch that sounds best: -Stage velvet-train-pick -Name epoch-<n>", flush=True)


if __name__ == "__main__":
    main()
