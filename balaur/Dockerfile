# Balaur - training Lyra's relaxed-narration LoRA on the PC's NVIDIA card (setup-training.ps1 builds and runs it).
# Build from the repository root: docker build -f balaur/Dockerfile -t balaur-lyra-training .
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/work/hf HF_HUB_DISABLE_PROGRESS_BARS=1
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg && rm -rf /var/lib/apt/lists/*
# CUDA comes inside the torch wheels; the PC only needs a current NVIDIA driver
RUN pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
# Triton builds a small helper with a C compiler the first time a fused kernel runs
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY pyproject.toml README.md ./
COPY omnivoice ./omnivoice
# s3prl: the speaker-likeness model (WavLM) the judge uses is loaded through it
RUN pip install -e ".[lora]" faster-whisper pyarrow huggingface_hub s3prl
COPY balaur ./balaur
CMD ["bash", "balaur/train.sh", "help"]
