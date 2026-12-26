# Balaur - Qwen3-TTS listening test on the PC's NVIDIA card (setup-training.ps1 -Stage qwen builds and runs it).
# Its own image: qwen-tts needs transformers 4.57, OmniVoice's training image has 5.x.
# Build from the repository root: docker build -f balaur/qwen.Dockerfile -t balaur-qwen-test .
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/work/hf HF_HUB_DISABLE_PROGRESS_BARS=1
# sox: qwen-tts calls the sox program; ffmpeg and libsndfile read and write the audio
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg sox && rm -rf /var/lib/apt/lists/*
# CUDA comes inside the torch wheels; the PC only needs a current NVIDIA driver
RUN pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
RUN pip install qwen-tts==0.1.1 "tokenizers>=0.22.0,<=0.23.0"
# the book reader's web side (balaur/qwen_server.py)
RUN pip install fastapi==0.115.6 "uvicorn==0.34.0" python-multipart==0.0.20
# velvet's LoRA: training (balaur/velvet_train.py) and the reader loading it
RUN pip install peft==0.17.1
WORKDIR /src
COPY balaur ./balaur
CMD ["python", "-m", "balaur.qwen_test", "--help"]
