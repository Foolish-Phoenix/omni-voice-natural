# Balaur - StyleTTS 2 on the PC's NVIDIA card: listening test, training on the sellable data, polishing sweep
# (setup-training.ps1 -Stage styletts-test | styletts | styletts-polish builds and runs it).
# Build from the repository root: docker build -f balaur/styletts.Dockerfile -t balaur-styletts .
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/work/hf HF_HUB_DISABLE_PROGRESS_BARS=1 \
    STYLETTS_DIR=/opt/StyleTTS2
# espeak-ng: text to phonemes (GPL - used to prepare data and to read; never built into our code);
# git + build-essential: StyleTTS 2's repository and monotonic_align (compiled at install)
RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng libsndfile1 ffmpeg git build-essential \
    && rm -rf /var/lib/apt/lists/*
# CUDA comes inside the torch wheels; the PC only needs a current NVIDIA driver
RUN pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
RUN pip install "transformers>=4.40,<6" accelerate soundfile librosa munch pyyaml einops einops-exts \
    phonemizer matplotlib tensorboard huggingface_hub pyarrow click pandas scipy tqdm \
    "git+https://github.com/resemble-ai/monotonic_align.git"
# StyleTTS 2 (MIT) at a fixed commit; its aligner checkpoint is re-saved with weights only (balaur/styletts.py)
RUN git clone https://github.com/yl4579/StyleTTS2 /opt/StyleTTS2 \
    && git -C /opt/StyleTTS2 checkout 5cedc71c333f8d8b8551ca59378bdcc7af4c9529
WORKDIR /src
COPY balaur ./balaur
RUN python -m balaur.styletts --safe-aligner
CMD ["python", "-m", "balaur.styletts_test", "--help"]
