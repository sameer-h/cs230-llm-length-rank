#!/usr/bin/env bash
# Milestone pipeline: data -> analysis -> baselines -> DistilBERT losses -> evaluation.
#
# Usage:  bash scripts/run_milestone.sh [prep|analyze|baselines|train|eval|all]
# Every stage skips work whose outputs already exist, so after a disconnect
# (e.g. a Colab session timing out) rerunning the same command resumes.
#
# Settings (override with environment variables):
#   DATA_DIR        processed data (default data/processed)
#   RESULTS_DIR     outputs (default results)
#   SOURCE          hf | parquet (default hf; parquet needs INPUT_GLOB)
#   LABEL_TOKENIZER tokenizer that counts response tokens (default gpt2)
#   ENCODER         encoder checkpoint (default distilbert-base-uncased)
#   TOP_K           number of most frequent models kept for baselines (default 6)
#   MAX_TRAIN       training examples per DistilBERT run (default 100000)
#   MAX_EVAL        validation examples used for monitoring (default 10000)
#   BATCH, EPOCHS, LR, MAX_LEN, SEED
#   LOSSES          DistilBERT losses to train (default: all five)
#   SIM_REQUESTS, SIM_SEEDS
set -euo pipefail

STAGE="${1:-all}"
DATA_DIR="${DATA_DIR:-data/processed}"
RESULTS_DIR="${RESULTS_DIR:-results}"
SOURCE="${SOURCE:-hf}"
INPUT_GLOB="${INPUT_GLOB:-}"
LABEL_TOKENIZER="${LABEL_TOKENIZER:-gpt2}"
ENCODER="${ENCODER:-distilbert-base-uncased}"
TOP_K="${TOP_K:-6}"
MAX_TRAIN="${MAX_TRAIN:-100000}"
MAX_EVAL="${MAX_EVAL:-10000}"
BATCH="${BATCH:-32}"
EPOCHS="${EPOCHS:-1}"
LR="${LR:-3e-5}"
MAX_LEN="${MAX_LEN:-512}"
SEED="${SEED:-0}"
LOSSES="${LOSSES:-mse_log bucket listmle pairwise pairwise_weighted}"
SIM_REQUESTS="${SIM_REQUESTS:-20000}"
SIM_SEEDS="${SIM_SEEDS:-20}"
PREDS="$RESULTS_DIR/preds"
export TOKENIZERS_PARALLELISM=false

log() { printf '\n==> %s\n' "$*"; }
want() { [[ "$STAGE" == "all" || "$STAGE" == "$1" ]]; }

if want prep; then
  if [[ -f "$DATA_DIR/test.parquet" ]]; then
    log "prep: $DATA_DIR already has splits, skipping"
  else
    log "prep: building $DATA_DIR from LMSYS-Chat-1M ($SOURCE)"
    extra=()
    [[ "$SOURCE" == "parquet" ]] && extra=(--input_glob "$INPUT_GLOB")
    python -m lenrank.data.prepare --source "$SOURCE" ${extra[@]+"${extra[@]}"} \
      --out_dir "$DATA_DIR" --label_tokenizer "$LABEL_TOKENIZER"
  fi
fi

MODELS=""
PRIMARY=""
if [[ -f "$DATA_DIR/train.parquet" ]]; then
  MODELS="$(python -m lenrank.select_models --data_dir "$DATA_DIR" --top_k "$TOP_K")"
  PRIMARY="${MODELS%% *}"
fi

if want analyze; then
  log "analyze: dataset statistics, length caps, label-noise ceiling"
  python -m lenrank.data.analyze --data_dir "$DATA_DIR" --out_dir "$RESULTS_DIR/analysis" --top_k "$TOP_K"
fi

if want baselines; then
  log "baselines on: $MODELS"
  # shellcheck disable=SC2086
  python -m lenrank.baselines --data_dir "$DATA_DIR" --models $MODELS \
    --methods prompt_len_lr tfidf_ridge random oracle --out_dir "$PREDS"
fi

if want train; then
  for loss in $LOSSES; do
    run="db_${loss}"
    if [[ -f "$PREDS/$run/test.parquet" ]]; then
      log "train: $run already finished, skipping"
      continue
    fi
    log "train: $run on $PRIMARY ($MAX_TRAIN examples, $EPOCHS epoch)"
    python -m lenrank.train --data_dir "$DATA_DIR" --models "$PRIMARY" --loss "$loss" \
      --encoder "$ENCODER" --max_len "$MAX_LEN" --batch_size "$BATCH" --lr "$LR" \
      --epochs "$EPOCHS" --max_train "$MAX_TRAIN" --max_eval "$MAX_EVAL" \
      --run_name "$run" --out_dir "$PREDS" --seed "$SEED"
  done
fi

if want eval; then
  runs=(random prompt_len_lr tfidf_ridge)
  for loss in $LOSSES; do
    [[ -f "$PREDS/db_${loss}/test.parquet" ]] && runs+=("db_${loss}")
  done
  compare=()
  for b in db_listmle db_pairwise db_mse_log db_bucket; do
    [[ -f "$PREDS/db_pairwise_weighted/test.parquet" && -f "$PREDS/$b/test.parquet" ]] \
      && compare+=("db_pairwise_weighted:$b")
  done
  log "eval on $PRIMARY: ${runs[*]}"
  python -m lenrank.evaluate --preds_dir "$PREDS" --runs "${runs[@]}" --model "$PRIMARY" \
    --n_requests "$SIM_REQUESTS" --n_seeds "$SIM_SEEDS" --compare ${compare[@]+"${compare[@]}"} \
    --out_dir "$RESULTS_DIR/eval"
fi

log "done ($STAGE)"
