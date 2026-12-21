#!/bin/bash
# Balaur - Lyra's relaxed-narration LoRA, run inside the training image (setup-training.ps1 starts it).
#   bash balaur/train.sh fetch | tokenize | trial | train | judge | merge NAME STEP
#   round 3 (continues from round 2's step 1500): round3 | judge3 | blend3 | guide3 | merge3 NAME STEP|BLEND
#   character voices test (a merged model reads one scene several ways): voices [NAME]
#   voice bank for characters (15 men, 15 women from round 1's readers, described, with samples): voicebank [NAME]
#   fantasy reading for the next round (public domain, sellable; no training, no graphics card): fantasy
#   Qwen listening test, Lyra's side (her clip for Qwen + her reading of the same texts): qwen-lyra [NAME]
#   round 2 (continues from round 1's step 4000): round2 | judge2 | blend2 STEP|BLEND STEP|BLEND [PCT] | guide2 STEP|BLEND [G,G] | merge2 NAME STEP|BLEND
# Everything is written under /work (E:\Balaur\lyra-training on the PC).
set -euo pipefail
cd /src
# No optional kernels from the Hugging Face hub: the rotary one is refused as untrusted when the model
# switches to evaluation (it crashed the first trial after step 50); the plain layers give the same result.
export USE_HUB_KERNELS=NO
export TRITON_LIBCUDA_PATH="$(python -m balaur.triton_libcuda)"
# Round 2 stopped at step 0 with the card full (8.07 GiB allocated); less fragmentation leaves more of it usable
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORK=/work
DATA=$WORK/data
TOKENS=$DATA/tokens
CONFIG=balaur/config/train_config_lyra_lora.json
DATA_CONFIG=balaur/config/data_config_lyra.json
RUN=$WORK/exp/lyra
TRIAL=$WORK/exp/trial
TOKENIZER=bosonai/higgs-audio-v2-tokenizer
# Round 2: Expresso dialogues + book lines with split quotes, on top of round 1 merged in
ROUND1_STEP=4000
ROUND1=$WORK/merged/round1
DATA2=$WORK/data2
CONFIG2=balaur/config/train_config_lyra2.json
DATA_CONFIG2=balaur/config/data_config_lyra2.json
RUN2=$WORK/exp/lyra2
# Round 3: book dialogue with moderate pitch + calm narration, on top of round 2's step 1500 (the flow the user
# chose), judged at guidance 1.4 (the one that softened step 1500's pitch jump)
ROUND2_STEP=1500
ROUND2=$WORK/merged/round2
DATA3=$WORK/data3
CONFIG3=balaur/config/train_config_lyra3.json
DATA_CONFIG3=balaur/config/data_config_lyra3.json
RUN3=$WORK/exp/lyra3
GUIDANCE3=1.4

fetch() {
  python -m balaur.fetch_selection --selection balaur/selection/utterances.tsv --out "$DATA"
}

tokenize() { # $1 data folder (default round 1's)
  local data="${1:-$DATA}"
  for split in train dev; do
    if [ -f "$data/tokens/$split/data.lst" ]; then echo "Tokens for $split already made"; continue; fi
    python -m omnivoice.scripts.extract_audio_tokens \
      --input_jsonl "$data/$split.jsonl" \
      --tar_output_pattern "$data/tokens/$split/audios/shard-%06d.tar" \
      --jsonl_output_pattern "$data/tokens/$split/txts/shard-%06d.jsonl" \
      --tokenizer_path "$TOKENIZER" \
      --nj_per_gpu 1 \
      --shuffle True
  done
}

# Latest fully saved checkpoint of a run (adapter and optimizer state both there), or nothing
latest() {
  local best="" step=0 d n
  for d in "$1"/checkpoint-*; do
    if [ -f "$d/adapter_model.safetensors" ] && [ -f "$d/optimizer.bin" ]; then
      n="${d##*checkpoint-}"
      if [[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -gt "$step" ]; then step=$n; best=$d; fi
    fi
  done
  echo "$best"
}

# A copy of the config: $1 output file, $2 steps, $3 save/eval steps, $4 checkpoint to resume from (may be empty)
config_copy() {
  python - "${CONFIG_SRC:-$CONFIG}" "$1" "$2" "$3" "${4:-}" <<'PY'
import json, sys
src, dst, steps, every, resume = sys.argv[1:6]
c = json.load(open(src))
c.update(steps=int(steps), save_steps=int(every), eval_steps=int(every), resume_from_checkpoint=resume or None)
json.dump(c, open(dst, "w"), indent=4)
PY
}

# The card check in setup-training.ps1 runs before hours of preparation; a game, launcher or browser opened
# meanwhile takes the memory training needs. Check again right before training and wait up to 30 min.
wait_for_card() { # $1 MiB needed
  local tries="${CARD_TRIES:-60}" free n
  for ((n = 1; n <= tries; n++)); do
    free="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -dc 0-9)"
    if [ "${free:-0}" -ge "$1" ]; then return 0; fi
    echo "Only ${free:-0} MiB of the graphics card is free - training needs $1 MiB."
    echo "Please close games, game launchers and other programs using the card; checking again in 30 s ($n/$tries)."
    sleep 30
  done
  echo "The card stayed busy - run this stage again once it is free (finished steps are skipped)."
  return 1
}

train_run() { # $1 output folder, $2 steps, $3 save every (CONFIG_SRC / DATA_CONFIG_USE pick round 2's)
  mkdir -p "$1"
  config_copy "$1/run_config.json" "$2" "$3" "$(latest "$1")"
  wait_for_card "${NEED_MIB:-6500}"
  accelerate launch --num_processes 1 -m omnivoice.cli.train \
    --train_config "$1/run_config.json" --data_config "${DATA_CONFIG_USE:-$DATA_CONFIG}" --output_dir "$1"
}

steps_of() { python -c "import json,sys;print(json.load(open(sys.argv[1]))['steps'])" "$1"; }

# A run's adapter: a step number, or a blend's folder name (blend-1000-1500)
adapter_in() { # $1 run folder, $2 step or blend
  if [[ "$2" =~ ^[0-9]+$ ]]; then echo "$1/checkpoint-$2"; else echo "$1/$2"; fi
}

adapter2() { adapter_in "$RUN2" "$1"; }

# A blend's folder name: blend-A-B, with -PCT when the first's share is not 50; a blend going in again is bX
blend_name() { # $1 first, $2 second (step numbers or blend folder names), $3 first's share in %
  local a="${1/#blend-/b}" b="${2/#blend-/b}"
  if [ "$3" = 50 ]; then echo "blend-$a-$b"; else echo "blend-$a-$b-$3"; fi
}

judge2() {
  python -m balaur.judge --runs "$RUN2" --voices /voices --work "$WORK" --base-model "$ROUND1" --out "$WORK/judge2"
}

round2() {
  if [ ! -f "$ROUND1/.complete" ]; then
    rm -rf "$ROUND1"
    omnivoice-merge-lora --base_model k2-fsa/OmniVoice --lora_adapter "$RUN/checkpoint-$ROUND1_STEP" \
      --output_dir "$ROUND1"
    touch "$ROUND1/.complete"
  fi
  python -m balaur.expresso --work "$WORK/expresso"
  python -m balaur.round2 --dialogue-rows balaur/selection/dialogue.tsv --round1 "$DATA" \
    --dialogue "$WORK/dialogue" --expresso "$WORK/expresso" --out "$DATA2"
  tokenize "$DATA2"
  CONFIG_SRC=$CONFIG2 DATA_CONFIG_USE=$DATA_CONFIG2 train_run "$RUN2" "$(steps_of "$CONFIG2")" 250
}

# Fantasy lines chosen for pauses and cadence around quotes (balaur/selection/fantasy.tsv): WAV + punctuated text +
# manifests in /work/fantasy. Not tokenized: which model trains on it (OmniVoice, Qwen) is not decided yet.
fantasy() {
  python -m balaur.pick_fantasy fetch --work "$WORK/fantasy"
}

round3() {
  if [ ! -f "$ROUND2/.complete" ]; then
    rm -rf "$ROUND2"
    omnivoice-merge-lora --base_model "$ROUND1" --lora_adapter "$RUN2/checkpoint-$ROUND2_STEP" --output_dir "$ROUND2"
    touch "$ROUND2/.complete"
  fi
  python -m balaur.round3 --round1 "$DATA" --dialogue "$WORK/dialogue" --out "$DATA3"
  tokenize "$DATA3"
  CONFIG_SRC=$CONFIG3 DATA_CONFIG_USE=$DATA_CONFIG3 train_run "$RUN3" "$(steps_of "$CONFIG3")" 100
}

judge3() { # $@ more judge arguments (the guidance test's)
  python -m balaur.judge --runs "$RUN3" --voices /voices --work "$WORK" --base-model "$ROUND2" --out "$WORK/judge3" \
    --guidance "$GUIDANCE3" "$@"
}

case "${1:-help}" in
  fetch) fetch ;;
  tokenize) tokenize ;;
  trial) fetch; tokenize; rm -rf "$TRIAL"; train_run "$TRIAL" 50 50 ;;
  train) fetch; tokenize; train_run "$RUN" "$(python -c "import json;print(json.load(open('$CONFIG'))['steps'])")" 500 ;;
  judge) python -m balaur.judge --runs "$RUN" --voices /voices --work "$WORK" ;;
  merge)
    name="${2:?name}"; step="${3:?checkpoint step}"
    omnivoice-merge-lora --base_model k2-fsa/OmniVoice --lora_adapter "$RUN/checkpoint-$step" \
      --output_dir "$WORK/merged/$name" ;;
  round2) round2 ;;
  judge2) judge2 ;;
  blend2) # between two round-2 checkpoints or blends, then judged next to them (only the new blend is read);
          # an optional share of the first in % (default 50: halfway)
    a="${2:?first step or blend}"; b="${3:?second step or blend}"; pct="${4:-50}"
    python -m balaur.blend --a "$(adapter2 "$a")" --b "$(adapter2 "$b")" --out "$RUN2/$(blend_name "$a" "$b" "$pct")" \
      --weight "$(python -c "import sys;print(int(sys.argv[1])/100)" "$pct")"
    judge2 ;;
  guide2) # the guidance test: one reading (a step or a blend) again at guidance 1.0 and 1.25, and at the server's
          # 1.5 with another draw; read and measured next to the others in judge2
    step="${2:?step or blend}"; guidances="${3:-1.0,1.25}"
    if [[ "$step" =~ ^[0-9]+$ ]]; then step="step-$step"; fi
    python -m balaur.judge --runs "$RUN2" --voices /voices --work "$WORK" --base-model "$ROUND1" --out "$WORK/judge2" \
      --variants "$step" --guidances "$guidances" ;;
  merge2)
    name="${2:?name}"; step="${3:?checkpoint step}"
    omnivoice-merge-lora --base_model "$ROUND1" --lora_adapter "$(adapter2 "$step")" \
      --output_dir "$WORK/merged/$name" ;;
  round3) round3 ;;
  fantasy) fantasy ;;
  judge3) judge3 ;;
  blend3)
    a="${2:?first step or blend}"; b="${3:?second step or blend}"; pct="${4:-50}"
    python -m balaur.blend --a "$(adapter_in "$RUN3" "$a")" --b "$(adapter_in "$RUN3" "$b")" \
      --out "$RUN3/$(blend_name "$a" "$b" "$pct")" --weight "$(python -c "import sys;print(int(sys.argv[1])/100)" "$pct")"
    judge3 ;;
  guide3)
    step="${2:?step or blend}"; guidances="${3:-1.25,1.5}"
    if [[ "$step" =~ ^[0-9]+$ ]]; then step="step-$step"; fi
    judge3 --variants "$step" --guidances "$guidances" ;;
  merge3)
    name="${2:?name}"; step="${3:?checkpoint step}"
    omnivoice-merge-lora --base_model "$ROUND2" --lora_adapter "$(adapter_in "$RUN3" "$step")" \
      --output_dir "$WORK/merged/$name" ;;
  voices)
    name="${2:-lyra-r3}"; cast="${3:-}"
    python -m balaur.voices_test --model "$WORK/merged/$name" --voices /voices --out "$WORK/voices-test" \
      --bank "$WORK/voicebank" ${cast:+--cast "$cast"} ;;
  voicebank)
    name="${2:-lyra-r3}"
    python -m balaur.voicebank --model "$WORK/merged/$name" --data "$DATA" --out "$WORK/voicebank" ;;
  qwen-lyra)
    name="${2:-lyra-r3}"
    python -m balaur.qwen_lyra --model "$WORK/merged/$name" --voices /voices --out "$WORK/qwen-test" ;;
  *) echo "Got: '${*}'"
     echo "Usage: train.sh fetch | tokenize | trial | train | judge | merge NAME STEP | round2 | judge2 | blend2 STEP|BLEND STEP|BLEND [PCT] | guide2 STEP|BLEND [G,G] | merge2 NAME STEP|BLEND | round3 | judge3 | blend3 … | guide3 … | merge3 NAME STEP|BLEND | voices [NAME [CAST]] | voicebank [NAME] | qwen-lyra [NAME]"
     exit 2 ;;
esac
