#!/usr/bin/env bash
# Pipeline for "Learning Calibrated Response-Length Distributions for Fair LLM Scheduling".
#
# Usage:  bash scripts/run_milestone.sh <stage> [<stage> ...]
#
# Part A, logged LMSYS replies (one reply per prompt; the milestone's single-draw testbed):
#   prep          LMSYS-Chat-1M -> filtered, labeled, deduplicated splits
#   analyze       per-model length stats, caps, label-noise ceiling
#   logs_train    DistilBERT heads on Vicuna-13B logs (LOG_LOSSES, default: dist l1 mse_log listmle)
#   logs_eval     CRPS, coverage, Kendall tau and a calibration figure for those runs
#   extras        cheap reference predictors (prompt length, TF-IDF, random, oracle)
# Part B, Qwen2.5-1.5B-Instruct generations (the main study's labels):
#   gen_smoke     20 test prompts x 20 answers into a separate folder, to measure throughput
#   gen           GEN_STAGES (default: test), resumable; then train_l1 train_l4 train_l20 val
#   gen_analyze   length stats, between/within-prompt variance, throughput projection
#   arms          build the 1x / 4x / 20x training arms from the generations
#   qwen_train    distribution head and L1 on one arm (ARM, default arm_1x); skipped if not built
#   qwen_eval     metrics on the Qwen test set (20 answers per prompt)
#
# Every stage skips work whose outputs already exist, so rerunning after a disconnect resumes.
#
# Settings (environment variables):
#   DATA_DIR, RESULTS_DIR, GEN_DIR, ARMS_DIR      paths (defaults under data/ and results/)
#   SOURCE, INPUT_GLOB, LABEL_TOKENIZER           data prep (default: hf, gpt2)
#   ENCODER, MAX_TRAIN, MAX_EVAL, BATCH, EPOCHS, LR, MAX_LEN, SEED, PRECISION, CAP, N_BINS
#   LOG_LOSSES, QWEN_LOSSES, GEN_STAGES, GEN_BACKEND, GEN_GPU_MEM, GEN_MODEL, GEN_EXTRA, ARM
set -euo pipefail

DATA_DIR="${DATA_DIR:-data/processed}"
RESULTS_DIR="${RESULTS_DIR:-results}"
GEN_DIR="${GEN_DIR:-data/qwen_gen}"
ARMS_DIR="${ARMS_DIR:-data/qwen}"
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
PRECISION="${PRECISION:-auto}"
CAP="${CAP:-2048}"
N_BINS="${N_BINS:-64}"
LOG_LOSSES="${LOG_LOSSES:-dist l1 mse_log listmle}"
QWEN_LOSSES="${QWEN_LOSSES:-dist l1}"
GEN_STAGES="${GEN_STAGES:-test}"
GEN_BACKEND="${GEN_BACKEND:-auto}"
GEN_GPU_MEM="${GEN_GPU_MEM:-0.85}"
GEN_MODEL="${GEN_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
GEN_EXTRA="${GEN_EXTRA:-}"
ARM="${ARM:-arm_1x}"
QWEN_MODEL_NAME="qwen2.5-1.5b-instruct"
PREDS="$RESULTS_DIR/preds"
export TOKENIZERS_PARALLELISM=false

log() { printf '\n==> %s\n' "$*"; }

train_run() {  # train_run <data_dir> <model> <loss> <run_name>
  local data="$1" model="$2" loss="$3" run="$4"
  if [[ -f "$PREDS/$run/test.parquet" ]]; then
    log "train: $run already finished, skipping"
    return
  fi
  log "train: $run ($loss on $model, up to $MAX_TRAIN examples)"
  python -m lenrank.train --data_dir "$data" --models "$model" --loss "$loss" \
    --encoder "$ENCODER" --max_len "$MAX_LEN" --batch_size "$BATCH" --lr "$LR" \
    --epochs "$EPOCHS" --max_train "$MAX_TRAIN" --max_eval "$MAX_EVAL" \
    --cap "$CAP" --n_bins "$N_BINS" --precision "$PRECISION" \
    --run_name "$run" --out_dir "$PREDS" --seed "$SEED"
}

primary_model() {
  python -m lenrank.select_models --data_dir "$DATA_DIR" --top_k 1
}

run_stage() {
  case "$1" in
    prep)
      if [[ -f "$DATA_DIR/test.parquet" ]]; then
        log "prep: $DATA_DIR already has splits, skipping"
      else
        log "prep: building $DATA_DIR from LMSYS-Chat-1M ($SOURCE)"
        local extra=()
        [[ "$SOURCE" == "parquet" ]] && extra=(--input_glob "$INPUT_GLOB")
        python -m lenrank.data.prepare --source "$SOURCE" ${extra[@]+"${extra[@]}"} \
          --out_dir "$DATA_DIR" --label_tokenizer "$LABEL_TOKENIZER"
      fi ;;
    analyze)
      if [[ -f "$RESULTS_DIR/analysis/noise_ceiling.json" ]]; then
        log "analyze: already done, skipping"
      else
        log "analyze: dataset statistics, caps, label-noise ceiling"
        python -m lenrank.data.analyze --data_dir "$DATA_DIR" --out_dir "$RESULTS_DIR/analysis" --top_k "$TOP_K"
      fi ;;
    logs_train)
      local m; m="$(primary_model)"
      for loss in $LOG_LOSSES; do train_run "$DATA_DIR" "$m" "$loss" "db_${loss}"; done ;;
    logs_eval)
      local m runs=(); m="$(primary_model)"
      for loss in $LOG_LOSSES; do
        [[ -f "$PREDS/db_${loss}/test.parquet" ]] && runs+=("db_${loss}")
      done
      log "logs_eval on $m: ${runs[*]+${runs[*]}}"
      python -m lenrank.eval_dist --preds_dir "$PREDS" --runs ${runs[@]+"${runs[@]}"} --model "$m" \
        --cap "$CAP" --data_dir "$DATA_DIR" --out_dir "$RESULTS_DIR/eval_logs" ;;
    extras)
      local models; models="$(python -m lenrank.select_models --data_dir "$DATA_DIR" --top_k "$TOP_K")"
      log "extras on: $models"
      # shellcheck disable=SC2086
      python -m lenrank.baselines --data_dir "$DATA_DIR" --models $models \
        --methods prompt_len_lr tfidf_ridge random oracle --out_dir "$PREDS" ;;
    gen_smoke)
      log "gen_smoke: 20 test prompts x 20 answers -> ${GEN_DIR}_smoke"
      python -m lenrank.gen.generate --data_dir "$DATA_DIR" --out_dir "${GEN_DIR}_smoke" --stage test \
        --limit_prompts 20 --model "$GEN_MODEL" --backend "$GEN_BACKEND" --gpu_mem "$GEN_GPU_MEM" \
        --max_tokens "$CAP" $GEN_EXTRA ;;
    gen)
      log "gen: stages $GEN_STAGES -> $GEN_DIR"
      # shellcheck disable=SC2086
      python -m lenrank.gen.generate --data_dir "$DATA_DIR" --out_dir "$GEN_DIR" --stage $GEN_STAGES \
        --model "$GEN_MODEL" --backend "$GEN_BACKEND" --gpu_mem "$GEN_GPU_MEM" --max_tokens "$CAP" $GEN_EXTRA ;;
    gen_analyze)
      log "gen_analyze: $GEN_DIR -> $RESULTS_DIR/analysis_qwen"
      python -m lenrank.gen.analyze_gen --gen_dir "$GEN_DIR" --out_dir "$RESULTS_DIR/analysis_qwen" ;;
    arms)
      log "arms: $GEN_DIR -> $ARMS_DIR"
      python -m lenrank.gen.make_arms --gen_dir "$GEN_DIR" --data_dir "$DATA_DIR" --out_dir "$ARMS_DIR" ;;
    qwen_train)
      if [[ ! -f "$ARMS_DIR/$ARM/train.parquet" ]]; then
        log "qwen_train: $ARMS_DIR/$ARM is not built yet (run gen and arms first), skipping"
        return 0
      fi
      for loss in $QWEN_LOSSES; do
        train_run "$ARMS_DIR/$ARM" "$QWEN_MODEL_NAME" "$loss" "qwen_${ARM}_${loss}_s${SEED}"
      done ;;
    qwen_eval)
      local runs=()
      for loss in $QWEN_LOSSES; do
        [[ -f "$PREDS/qwen_${ARM}_${loss}_s${SEED}/test.parquet" ]] && runs+=("qwen_${ARM}_${loss}_s${SEED}")
      done
      if [[ ${#runs[@]} -eq 0 ]]; then
        log "qwen_eval: no finished runs for $ARM, skipping"
        return 0
      fi
      log "qwen_eval: ${runs[*]}"
      python -m lenrank.eval_dist --preds_dir "$PREDS" --runs ${runs[@]+"${runs[@]}"} --model "$QWEN_MODEL_NAME" \
        --cap "$CAP" --data_dir "$ARMS_DIR/$ARM" --out_dir "$RESULTS_DIR/eval_qwen_${ARM}" ;;
    *)
      echo "unknown stage: $1" >&2; exit 2 ;;
  esac
}

[[ $# -ge 1 ]] || { sed -n '2,22p' "$0"; exit 1; }
for stage in "$@"; do run_stage "$stage"; done
log "done ($*)"
