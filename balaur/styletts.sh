#!/bin/bash
# Balaur - StyleTTS 2 on the sellable data, run inside its image (setup-training.ps1 -Stage styletts-* starts it).
#   bash balaur/styletts.sh test [MODEL]        the listening test into /work/qwen-test; MODEL: base (default),
#                                               trained (newest training checkpoint), polished (newest sweep),
#                                               epoch-N (training's epoch N, from 1), polish-N (sweep step N)
#   bash balaur/styletts.sh trial               fantasy fetch + training lists, then 30 steps on the longest lines
#   bash balaur/styletts.sh train               the same, then the main training (resumes where it stopped)
#   bash balaur/styletts.sh polish-trial        polish data from the newest training checkpoint, then 20 steps
#   bash balaur/styletts.sh polish              the polishing sweep (resumes where it stopped)
# Everything is written under /work/styletts (E:\Balaur\lyra-training\styletts on the PC).
set -euo pipefail
cd /src
WORK=/work
DATA=$WORK/styletts/data
RUN=$WORK/styletts/run
POLISH=$WORK/styletts/polish

lists() {
  python -m balaur.pick_fantasy fetch --work "$WORK/fantasy"
  python -m balaur.styletts_data --work "$WORK" --out "$DATA"
}

# The newest main-training checkpoint (an epoch's, else the latest step's)
trained() {
  local newest
  newest="$(ls -t "$RUN"/epoch_2nd_*.pth "$RUN"/step_latest.pth 2>/dev/null | head -n 1 || true)"
  if [ -z "$newest" ]; then echo "No training checkpoint in $RUN yet - run the styletts stage first." >&2; exit 1; fi
  echo "$newest"
}

# A model name from setup-training.ps1 (-Name) as a checkpoint file; nothing for the base model
model_file() {
  local n
  case "$1" in
    base) echo "" ;;
    trained) trained ;;
    polished) n="$(ls -t "$POLISH"/polish_*.pth 2>/dev/null | head -n 1 || true)"
              if [ -z "$n" ]; then echo "No polish checkpoint in $POLISH yet." >&2; exit 1; fi; echo "$n" ;;
    epoch-[0-9]*) printf '%s/epoch_2nd_%05d.pth\n' "$RUN" "$(( ${1#epoch-} - 1 ))" ;;
    polish-[0-9]*) printf '%s/polish_%05d.pth\n' "$POLISH" "${1#polish-}" ;;
    *) echo "Unknown model '$1' - base, trained, polished, epoch-N or polish-N" >&2; exit 2 ;;
  esac
}

case "${1:-help}" in
  test)
    ck="$(model_file "${2:-base}")"
    if [ -n "$ck" ] && [ ! -f "$ck" ]; then echo "No $ck" >&2; exit 1; fi
    python -m balaur.styletts_test --out "$WORK/qwen-test" --work "$WORK" ${ck:+--checkpoint "$ck"} ;;
  trial) lists; python -m balaur.styletts_train --data "$DATA" --run "$RUN" --trial ;;
  train) lists; python -m balaur.styletts_train --data "$DATA" --run "$RUN" ;;
  polish-trial)
    ck="$(trained)"
    python -m balaur.styletts_polish prepare --checkpoint "$ck" --data "$DATA" --out "$POLISH"
    python -m balaur.styletts_polish sweep --checkpoint "$ck" --out "$POLISH" --trial ;;
  polish)
    ck="$(trained)"
    python -m balaur.styletts_polish prepare --checkpoint "$ck" --data "$DATA" --out "$POLISH"
    python -m balaur.styletts_polish sweep --checkpoint "$ck" --out "$POLISH" ;;
  *) echo "Got: '${*}'"
     echo "Usage: styletts.sh test [base|trained|polished|epoch-N|polish-N] | trial | train | polish-trial | polish"
     exit 2 ;;
esac
