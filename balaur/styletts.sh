#!/bin/bash
# Balaur - StyleTTS 2 on the sellable data, run inside its image (setup-training.ps1 -Stage styletts-* starts it).
#   bash balaur/styletts.sh test [MODEL]        the listening test into /work/qwen-test; MODEL: base (default),
#                                               trained (newest training checkpoint), polished (newest sweep),
#                                               epoch-N (training's epoch N, from 1), polish-N (sweep step N)
#   bash balaur/styletts.sh trial               fantasy fetch + training lists, then 30 steps on the longest lines
#   bash balaur/styletts.sh train               the same, then the main training (resumes where it stopped)
#   bash balaur/styletts.sh polish-trial        polish data from the newest training checkpoint, then 20 steps
#   bash balaur/styletts.sh polish              the polishing sweep (resumes where it stopped)
#   bash balaur/styletts.sh long-trial          the long-lines experiment: its own lists and run (styletts/run-long),
#   bash balaur/styletts.sh long                fewer but longer lines and a longer crop, from the LibriTTS model;
#                                               BALAUR_LONG_MIN_SECONDS, _MAX_SECONDS, _LINES, _MAX_LEN, _EPOCHS
# Everything is written under /work/styletts (E:\Balaur\lyra-training\styletts on the PC).
set -euo pipefail
cd /src
WORK=/work
DATA=$WORK/styletts/data
RUN=$WORK/styletts/run
POLISH=$WORK/styletts/polish
DATA_LONG=$WORK/styletts/data-long
RUN_LONG=$WORK/styletts/run-long

# The long-lines experiment (the user, 2026-12-23: "longer clips, significantly less of them"): its own names, so the
# main run's memory settings still set in the window do not carry over
long_env() {
  export BALAUR_STYLETTS_MIN_SECONDS="${BALAUR_LONG_MIN_SECONDS:-7}"
  export BALAUR_STYLETTS_MAX_SECONDS="${BALAUR_LONG_MAX_SECONDS:-14}"
  export BALAUR_STYLETTS_MAX_LINES="${BALAUR_LONG_LINES:-1500}"
  export BALAUR_STYLETTS_MAX_LEN="${BALAUR_LONG_MAX_LEN:-120}"
  export BALAUR_STYLETTS_LISTEN_EVERY="${BALAUR_LONG_LISTEN_EVERY:-250}"
  LONG_EPOCHS="${BALAUR_LONG_EPOCHS:-3}"
  echo "Long lines: ${BALAUR_STYLETTS_MIN_SECONDS}-${BALAUR_STYLETTS_MAX_SECONDS} s, ${BALAUR_STYLETTS_MAX_LINES} lines, crop ${BALAUR_STYLETTS_MAX_LEN} frames, ${LONG_EPOCHS} epochs"
  python -m balaur.pick_fantasy fetch --work "$WORK/fantasy"
  python -m balaur.styletts_data --work "$WORK" --out "$DATA_LONG"
}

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
    long) n="$(ls -t "$RUN_LONG"/epoch_2nd_*.pth "$RUN_LONG"/step_latest.pth 2>/dev/null | head -n 1 || true)"
          if [ -z "$n" ]; then echo "No checkpoint in $RUN_LONG yet - run the styletts-long stage first." >&2; exit 1; fi
          echo "$n" ;;
    polished) n="$(ls -t "$POLISH"/polish_*.pth 2>/dev/null | head -n 1 || true)"
              if [ -z "$n" ]; then echo "No polish checkpoint in $POLISH yet." >&2; exit 1; fi; echo "$n" ;;
    epoch-[0-9]*) printf '%s/epoch_2nd_%05d.pth\n' "$RUN" "$(( ${1#epoch-} - 1 ))" ;;
    polish-[0-9]*) printf '%s/polish_%05d.pth\n' "$POLISH" "${1#polish-}" ;;
    *) echo "Unknown model '$1' - base, trained, long, polished, epoch-N or polish-N" >&2; exit 2 ;;
  esac
}

case "${1:-help}" in
  test)
    ck="$(model_file "${2:-base}")"
    if [ -n "$ck" ] && [ ! -f "$ck" ]; then echo "No $ck" >&2; exit 1; fi
    python -m balaur.styletts_test --out "$WORK/qwen-test" --work "$WORK" ${ck:+--checkpoint "$ck"} ;;
  trial) lists; python -m balaur.styletts_train --data "$DATA" --run "$RUN" --trial ;;
  train) lists; python -m balaur.styletts_train --data "$DATA" --run "$RUN" ;;
  long-trial) long_env; python -m balaur.styletts_train --data "$DATA_LONG" --run "$RUN_LONG" --trial ;;
  long) long_env; python -m balaur.styletts_train --data "$DATA_LONG" --run "$RUN_LONG" --epochs "$LONG_EPOCHS" ;;
  polish-trial)
    ck="$(trained)"
    python -m balaur.styletts_polish prepare --checkpoint "$ck" --data "$DATA" --out "$POLISH"
    python -m balaur.styletts_polish sweep --checkpoint "$ck" --out "$POLISH" --trial ;;
  polish)
    ck="$(trained)"
    python -m balaur.styletts_polish prepare --checkpoint "$ck" --data "$DATA" --out "$POLISH"
    python -m balaur.styletts_polish sweep --checkpoint "$ck" --out "$POLISH" ;;
  *) echo "Got: '${*}'"
     echo "Usage: styletts.sh test [base|trained|long|polished|epoch-N|polish-N] | trial | train | long-trial | long | polish-trial | polish"
     exit 2 ;;
esac
