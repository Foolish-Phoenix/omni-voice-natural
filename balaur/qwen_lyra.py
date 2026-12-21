"""Lyra's side of the Qwen listening test (training image): her clip as a WAV with its words, for Qwen3-TTS to clone,
and her reading of the test texts with the merged model the books use, so the voices can be heard side by side.

    python -m balaur.qwen_lyra --model /work/merged/lyra-r3 --voices /voices --out /work/qwen-test

Writes lyra-clip.wav + lyra-clip.txt and 0-lyra-r3/<reading>.wav. A file already there is kept.
"""

import argparse
import os

import numpy as np

from balaur import listening

GUIDANCE = 1.5      # the Balaur server's setting
DENOISE = False     # the Balaur server's setting
SEED = 1234


def main() -> None:
    import torch

    with torch.inference_mode():
        _render()


def _render() -> None:
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig, VoiceClonePrompt

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="a merged model folder, e.g. /work/merged/lyra-r3")
    ap.add_argument("--voices", default="/voices")
    ap.add_argument("--out", default="/work/qwen-test")
    ap.add_argument("--work", default="/work")
    ap.add_argument("--device", default="cuda:0", help="cpu for a slow check without a graphics card")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    label = f"0-{os.path.basename(os.path.normpath(args.model))}"
    folder = os.path.join(args.out, label)
    os.makedirs(folder, exist_ok=True)
    work = [(name, paras) for name, paras in listening.readings(args.work, here)
            if not os.path.exists(os.path.join(folder, f"{name}.wav"))]
    clip = os.path.join(args.out, "lyra-clip.wav")
    if not work and os.path.exists(clip):
        print("Lyra's readings are already there", flush=True)
        return
    model = OmniVoice.from_pretrained(args.model, device_map=args.device,
                                      dtype=torch.float32 if args.device == "cpu" else torch.float16)
    lyra = VoiceClonePrompt.load(os.path.join(args.voices, "lyra-ov.pt"))
    rate = model.sampling_rate
    if not os.path.exists(clip):
        tokens = lyra.ref_audio_tokens.to(model.audio_tokenizer.device).unsqueeze(0)
        sf.write(clip, model.audio_tokenizer.decode(tokens).audio_values[0].cpu().float().numpy().squeeze(), rate)
        with open(os.path.join(args.out, "lyra-clip.txt"), "w") as fh:
            fh.write(lyra.ref_text.strip() + "\n")
        print("Lyra's clip written for Qwen to clone", flush=True)
    config = OmniVoiceGenerationConfig(guidance_scale=GUIDANCE, denoise=DENOISE)
    for name, paragraphs in work:
        pieces = []
        for i, text in enumerate(paragraphs):
            torch.manual_seed(SEED + i)
            audio = model.generate(text=text, voice_clone_prompt=lyra, generation_config=config)[0]
            pieces.append(listening.trim(np.asarray(audio, dtype=np.float32).squeeze(), rate))
        sf.write(os.path.join(folder, f"{name}.wav"), listening.join(pieces, rate), rate)
        print(f"Read: {label}/{name}", flush=True)


if __name__ == "__main__":
    main()
