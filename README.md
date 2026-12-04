# Learning Calibrated Response-Length Distributions for Fair LLM Scheduling

Our CS230 project (Stanford, Autumn 2026), by Sameer Hussain and Shannon Komguem. The full plan is
in [PROPOSAL.md](PROPOSAL.md).

If an LLM server answers requests in arrival order, a quick question can end up stuck behind a long
essay. Knowing roughly how long each response will be lets a scheduler do better. We train
DistilBERT to read a prompt and predict a distribution over the response length (64 log-spaced
bins, trained with a censored likelihood), instead of a single number. Then we want to answer two
questions:

1. With a fixed budget of 40,000 generations, is it better to answer 40,000 prompts once, 10,000
   prompts 4 times each, or 2,000 prompts 20 times each?
2. Does a scheduler that uses the whole predicted distribution (a Gittins index plus a fairness
   deadline) do better than one that only has a point estimate?

The labels come from Qwen2.5-1.5B-Instruct answering English first-turn prompts from LMSYS-Chat-1M,
run in vLLM in fp16 with the model's default sampling settings (temperature 0.7, top-p 0.8, top-k
20, repetition penalty 1.1). Responses are capped at 2,048 tokens, and the ones that hit the cap are
treated as censored. We also use the logged LMSYS replies, which have one reply per prompt, as a
second test set.

## Progress so far (milestone 1)

Done so far: the LMSYS data pipeline, runs on logged Vicuna-13B replies, the Qwen test set (1,000
prompts x 20 answers), and the 1x training arm (40,000 prompts x 1, plus a 1,000 x 4 validation
set). Still to do: the 4x and 20x arms, three seeds per arm, the TIE baseline, the
continuous-batching simulator, and the schedulers themselves.

Results so far, one run each (CRPS is in tokens, lower is better):

| Test set | Method | CRPS | 90% / 50% coverage | Kendall tau_b |
| --- | --- | --- | --- | --- |
| Vicuna-13B logs, 30,003 prompts x 1 | distribution head | 58.9 | 91.7% / 51.0% | 0.622 (mean) / 0.625 (median) |
| | L1 regression | 82.9 | n/a | 0.622 |
| Qwen 1x arm, 1,000 prompts x 20 | distribution head | 96.0 | 92.9% / 53.7% | 0.619 (mean) / 0.628 (median) |
| | L1 regression | 129.6 | n/a | 0.629 |

In short: even though every training prompt has just one answer, the predicted intervals come out
close to calibrated. They are a little too wide (by up to 2 points on the logs and 4 on Qwen). CRPS
is 26 to 29% lower than L1 regression with about the same point accuracy, so the gain comes from
modeling uncertainty. Ranking is about the same for every method, and on Qwen most of what is left
there is model error. We haven't tested any scheduling yet; that's the second half of the project.

## Repository layout

```
lenrank/
  data/prepare.py      LMSYS-Chat-1M -> filtered, labeled, deduplicated splits (split by prompt hash)
  data/analyze.py      per-model length stats, generation caps, label-noise ceiling
  data/synthetic.py    small fake dataset with the LMSYS schema (tests and rehearsals)
  data/dataset.py      PyTorch dataset and dynamic-padding collate
  gen/generate.py      Qwen2.5-1.5B-Instruct generations, nested budget design, resumable chunks
  gen/make_arms.py     1x / 4x / 20x training arms + shared val and test sets
  gen/analyze_gen.py   length stats, between/within-prompt variance, throughput projection
  models/encoder.py    DistilBERT encoder + pooling + linear head
  dist.py              log-spaced bins, censored NLL, quantiles, CRPS, interval coverage
  losses.py            censored NLL (dist), L1, MSE on log length, ListMLE, bucket and pairwise losses
  train.py             training loop (CUDA / Apple MPS / CPU); predictions, logs, timing
  eval_dist.py         CRPS, coverage, NLL, Kendall tau, calibration figure, LaTeX rows
  baselines.py         prompt-length regression, TF-IDF ridge, random, oracle
  metrics.py           Kendall tau-b, pairwise and length-weighted pairwise accuracy
  sim/simulator.py     discrete-event single-server queue, validated against M/G/1 theory
  evaluate.py          simulated latency for non-preemptive orderings (scheduling experiments)
  select_models.py     most frequent answering models in the training split
scripts/run_milestone.sh          the pipeline, stage by stage, resumable
scripts/figures/                  report figures rebuilt from the evaluation CSVs
notebooks/colab_milestone_v2.ipynb  runs the pipeline on a Colab GPU, outputs to Google Drive
tests/                 pytest suite (offline, tiny random models)
milestone/             LaTeX milestone (CS230 template)
```

## Setup

```bash
conda create -n cs230 python=3.11 -y && conda activate cs230
pip install -r requirements.txt
hf auth login   # read token; accept the dataset license first:
                # https://huggingface.co/datasets/lmsys/lmsys-chat-1m
```

Generating with Qwen also needs vLLM on a CUDA GPU (`pip install vllm`). Without it,
`lenrank.gen.generate --backend auto` falls back to Hugging Face `generate`, which works but is much slower.

## Running

### Validation prompt error analysis

`scripts.analyze_prompt_errors` reproduces the cross-seed highest-CRPS prompt ranking and
top-20-versus-rest statistics used for the arms-v2 error analysis. Download only validation
predictions, probability arrays, metadata, and the original validation prompts from Modal:

```bash
mkdir -p results/error_inputs/runs results/error_inputs/data
for run in dist-1x-s0 dist-1x-s1 dist-1x-s2; do
  mkdir -p "results/error_inputs/runs/$run"
  for file in val.parquet val_probs.npy meta.json; do
    modal volume get lenrank-qwen-data "arm_runs/arms-v2/$run/$file" "results/error_inputs/runs/$run/$file"
  done
done
modal volume get lenrank-qwen-data qwen_arms_v2/arm_1x/val.parquet results/error_inputs/data/val.parquet
python -m scripts.analyze_prompt_errors \
  --preds_dir results/error_inputs/runs \
  --data_path results/error_inputs/data/val.parquet \
  --out_dir results/error_analysis
```

Outputs are `prompt_ranking.csv` (all prompts, including per-seed CRPS), `top_prompts.md`
(top 20 with full prompt text), and `summary.csv` (top 20, remaining prompts, all prompts).
CRPS is averaged over responses within each prompt and then across seeds, not computed from
an ensemble. Observed response lengths are capped at 2,048; cap hits include explicit
censoring flags or lengths at/above the cap. Statistics include average observed response
length, within-prompt length range, count/share of prompts with at least one cap hit,
and share of total prompt-level CRPS. Summary averages weight prompts equally.
All arms share validation prompts with four responses each; the training arm name does not
change that count. No test predictions are read. Generated reports include dataset text;
keep them private and do not commit them. This script does not generate response-text
companions or upload reports.

### Milestone pipeline

```bash
bash scripts/run_milestone.sh <stage> [<stage> ...]
```

| Stage | What it does |
| --- | --- |
| `prep`, `analyze` | Build the LMSYS splits; length statistics and label-noise ceiling |
| `logs_train`, `logs_eval` | DistilBERT heads on logged Vicuna-13B replies (dist, L1, MSE, ListMLE); CRPS, coverage, tau |
| `gen_smoke` | 20 test prompts x 20 answers in a separate folder, to measure throughput |
| `gen` | Qwen generations for `GEN_STAGES` (test, train_l1, train_l4, train_l20, val) |
| `gen_analyze`, `arms` | Generation statistics; build the three training arms |
| `qwen_train`, `qwen_eval` | Distribution head and L1 regression on one arm (`ARM`), scored on the 1,000 x 20 test set; arms not generated yet are skipped |
| `extras` | Cheap reference predictors (prompt length, TF-IDF, random, oracle) |

Every stage skips work that is already done, so if a run gets interrupted you can just rerun it. Paths and settings
are environment variables listed at the top of the script (`DATA_DIR`, `RESULTS_DIR`, `GEN_DIR`,
`ARMS_DIR`, `MAX_TRAIN`, `CAP`, ...). On Google Colab, open `notebooks/colab_milestone_v2.ipynb`.

Tests (offline, CPU, about a minute): `python -m pytest -q`

## Generating on Modal

The local commands remain unchanged. To prepare LMSYS splits and run Qwen generation on Modal,
first accept the LMSYS dataset access terms on Hugging Face and create a Modal Secret named
`huggingface-secret` containing an `HF_TOKEN` read token for that account. Then, from the
repository root with Python 3.11 or later:

```bash
pip install -r requirements-modal.txt
modal setup
modal volume create lenrank-qwen-data --version=2
modal run scripts/modal_prepare.py
python -m scripts.modal_generate --stages "test train_l1"
```

The preparation step refuses to overwrite an existing `processed` directory. Alternatively,
upload locally prepared splits with `modal volume put lenrank-qwen-data data/processed processed`.
The Volume is mounted at `/data`: processed splits are read from `/data/processed`, and
generation chunks, manifests, and logs are written to `/data/qwen_gen`. The Modal runner commits
the Volume after each completed chunk, so rerunning the same stage resumes from saved chunks.
Start with `--stages test --limit-prompts 2` to smoke-test the Modal setup before launching larger
stages. Rerunning the full stage regenerates any partially filled chunk. Run only one generator
at a time against this output directory: overlapping runs can overwrite each other's Volume data.
Do not replace processed splits while generating or resuming; ranks must refer to the same prompts.
The Python launcher submits a detached Modal app and exits; generation continues if the local
machine sleeps or disconnects. It prints a dashboard URL, function-call ID, and a command to
follow logs. Check for failures in those logs or retrieve the result with
`modal.FunctionCall.from_id("CALL_ID").get()` in Python. The original
`modal run scripts/modal_generate.py ...` entrypoint remains available; use `--detach` with that
command if it must survive client disconnection. Download generated results for the existing local
analysis and arm-building steps with:

```bash
modal volume get lenrank-qwen-data qwen_gen data/qwen_gen
```

The Modal image uses Python 3.11, a T4 GPU, and vLLM 0.19.0 with Triton attention. Modal authentication is configured
locally by `modal setup`; Modal is not required for local generation or tests.

## Gaussian length experiment on Modal

The Gaussian experiment fine-tunes the existing encoder to predict a mean and a positive
standard deviation in response-token units. Each generated response is one training example;
the default 20x arm has 2,000 prompts with 20 responses each. The loss is the uncensored
Gaussian NLL, both during training and
evaluation. Cap-hit responses are treated as exact for this first experiment.

Prepare the full generated data on the existing Volume (this refuses to overwrite an existing
output directory):

```bash
modal run scripts/modal_gaussian_prepare.py
```

This validates all stages and nested arms and writes `/data/qwen_arms_v1`. While processing
the chunks, it prints and stores `cap_report.json` with counts and percentages of responses
at the token limit, finish-reason counts, censoring flags and SHA-256 fingerprints, both by
stage and by arm/split. The 1x, 4x and 20x arms reuse responses; do not sum their counts as
independent generations. If outputs already exist, use a different `--output` name instead of
overwriting them; do not run concurrent preparation jobs with the same output name.

Edit a copy of `experiments/gaussian_20x.json` to configure an experiment, then submit it:

```bash
python -m scripts.modal_gaussian_train train --run-id gaussian-20x-s0 --config experiments/gaussian_20x.json
```

The detached launcher prints an app URL, function-call ID and log command. Run IDs must be
unique. Training uses validation only and writes the resolved configuration, input hashes,
code revision and source hash, logs, model, predictions, validation metrics and status under
`/data/gaussian_runs/<run-id>`. Once the run has trained successfully and its configuration
has been selected using validation, evaluate its saved checkpoint on the held-out test set:

```bash
python -m scripts.modal_gaussian_train test --run-id gaussian-20x-s0
```

Test evaluation refuses to overwrite existing predictions. Compare models on the same rows
with `lenrank.eval_dist`: CRPS is measured on the existing 1–2,048 token range and ranking
uses the predicted mean after clipping the distribution to that range. Gaussian NLL is a
continuous-density score without the normalizing constant and must not be compared numerically
with the categorical, censored NLL of the existing binned model. Interval coverage on censored
rows follows the existing approximate cap convention, not fully observed latent coverage.
The evaluation reports the Gaussian's predicted probability of a negative length.

For later ablations, use the cap-hit report to decide whether to implement a censored
likelihood; the initial experiment does not use it. Other possible variations include
the arm, seed, pooling, batch size, learning rate and epochs. Tune on validation, not test.
The normal distribution permits negative lengths, and treating cap-hit lengths as exact can
bias estimates; these limitations should be considered when interpreting results.
The opt-in censored variants below address the upper-cap likelihood without changing
these original Gaussian runs.

### Cap-aware Gaussian and log-normal experiments

`--loss gaussian_censored` and `--loss lognormal_censored` train with a **right-censored
likelihood**, not a distribution truncated and renormalized below 2,048. A completed
response contributes its density; a cap hit contributes the probability of reaching the
cap. Existing `--loss gaussian` behavior and its NLL convention remain unchanged.

For cap $C=2048$, let $d_i$ indicate censoring and $t_i=\min(\max(y_i,1),C)$.
An explicit censoring flag below the cap uses that observed threshold, not $C$.
Flags are combined with $y_i \ge C$; nonfinite labels and malformed flags are rejected.
Both heads use a positive softplus scale with a floor. The objectives include the full
density normalization, and the log-normal includes the Jacobian:

$$
\mathcal L_G=\frac1N\sum_i\left[
(1-d_i)\left(\log\sigma_i+\tfrac12\log(2\pi)
+\frac{(t_i-\mu_i)^2}{2\sigma_i^2}\right)
-d_i\log\Phi\left(\frac{\mu_i-t_i}{\sigma_i}\right)\right].
$$

$$
\mathcal L_{LN}=\frac1N\sum_i\left[
(1-d_i)\left(\log t_i+\log\sigma_i+\tfrac12\log(2\pi)
+\frac{(\log t_i-\mu_i)^2}{2\sigma_i^2}\right)
-d_i\log\Phi\left(\frac{\mu_i-\log t_i}{\sigma_i}\right)\right].
$$

Gaussian parameters are in tokens; log-normal parameters are in natural-log tokens.
Log survival is evaluated stably, including a float32 far-tail expansion to avoid
overflow/vanishing gradients in older PyTorch versions. These continuous mixed
density/survival NLLs must not be compared numerically with categorical NLL or the old
constant-free Gaussian/log-normal scores.

For predictions and scheduling use $Y=\min(\max(X,1),C)$: **all upper-tail probability
is retained at the cap**, not discarded. Scores are $E[Y]$, and exported quantiles are
clipped to `[1, C]`. The Gaussian can still put latent mass below zero; lower clipping
is preserved rather than introducing a lower-truncated model. CRPS and coverage retain
the repository's capped evaluation convention; censored interval coverage is not a
claim about fully observed latent lengths.

`experiments/cap_train.json` specifies six runs on the existing **160,000-row v2 1x arm**,
seeds 0/1/2 for each head. Settings were verified against the saved Modal reference specs:
Gaussian uses 6 epochs/patience 3; log-normal uses 10 epochs/patience 10. Both select by
validation CRPS. The log-normal parameterization, initialization, numerical validation, and capped-CRPS
integration grid are based on the uncensored implementation merged into `main` at
`894bcfa`. The original `--loss lognormal` behavior and full-support evaluation remain
available; `lognormal_censored` changes its likelihood and capped summaries, not the
encoder architecture. Metadata records that basis revision. The request pins the
encoder revision and train/validation/test SHA-256s. The launcher checks those hashes,
160,000/4,000/20,000 split sizes, prompt disjointness, and each seed's saved baseline
settings before submitting training. It does not generate data or adopt the partner
branch's study coordinator or Actions workflows.

```bash
# Inspect data/reference compatibility without starting training.
python -m scripts.modal_cap_experiments inspect
# Submit six independent, detached A10G jobs (or select --head and --seed).
python -m scripts.modal_cap_experiments train --receipt /path/to/cap-launch.json
# Relaunch only the three log-normal seeds under a fresh namespace after a code change.
python -m scripts.modal_cap_experiments train --head lognormal_censored \
  --study cap-aware-v2-lognormal-main-20261202 --receipt /path/to/lognormal-launch.json
```

Outputs are under `arm_runs/cap-aware-v2-20261202/<head>-1x-s<seed>/` on
`lenrank-qwen-data`: source snapshot, input/reference provenance, status, per-epoch
validation logs, resumable checkpoint, selected `model.pt`, predictions, and metrics.
The run refuses to overwrite an existing directory. If an interrupted training worker
has stopped, the same command with `--resume --head HEAD --seed SEED` restores its last
completed epoch; use the recorded source snapshot, not modified code.

Training and scheduling are separate. Training selects using validation, then writes
held-out predictions once from that selected checkpoint; it does not run queue simulations.
For local training use `python -m lenrank.train` with either new loss and
`--select_best val_crps`; selected checkpoints are retained even without `--save_model`.
To produce predictions separately, `lenrank.predict_gaussian` also supports both new
heads and checks input fingerprints before inference:

```bash
python -m lenrank.predict_gaussian --run_dir RUN_DIR --data_dir data/qwen_arms_v2/arm_1x --split test
```

It refuses to overwrite predictions. `lenrank.eval_dist` and `lenrank.arms_study` can
score both new heads and keep legacy Gaussian NLL conventions explicit.

After predictions are available, run just the two new predictors through the partner's
continuous-batching Gittins scheduler, independently of training:

```bash
# Local copy of the saved prediction folders, or an accessible mounted Volume.
python -m lenrank.sched_study --request experiments/cap_sched.json \
  --root /path/to/arm_runs --out_dir /path/to/new-scheduler-results
# The same explicit scheduling-only stage on Modal:
python -m scripts.modal_cap_experiments schedule --request experiments/cap_sched.json \
  --policies gittins --output cap-new-only
```

The request preserves the reference scheduler grid: training seeds 0/1/2, five simulation
seeds starting at 100, loads 0.5/0.7/0.8/0.9/0.95, 1/8 slots, prefill cost 0.015, and queue
recompute charging. By default it runs only the two new model-derived Gittins policies,
not old predictors, FCFS, or oracles. `--models` can select an individual predictor locally;
`--policies` explicitly selects other policy families.

Existing policies **do not need to be rerun** if their saved rows come from the same
workloads and simulator semantics. Standalone outputs include workload/implementation
provenance and predictor hashes. Combine compatible baseline outputs using local
`--reuse PATH` or Modal `--reuse OUTPUT_NAME`; `--combine-only` is available locally.
Raw partner cell caches lack sufficient provenance and are rejected rather than
silently treated as compatible. In that case run only the baseline policies needed for
comparison once under this command. New outputs never overwrite old results.

### Comparing Gaussian arms

The `gaussian_1x.json` and `gaussian_4x.json` configurations match the 20x baseline's
settings and pin its encoder revision. Train each with `modal_gaussian_train train`, then
evaluate each selected checkpoint with `modal_gaussian_train test`. Compare the three
completed run IDs without overwriting their results:

```bash
python -m scripts.modal_gaussian_compare \
  --run-1x RUN_1X --run-4x RUN_4X --run-20x RUN_20X --output COMPARISON_NAME
```

The detached job prints its app URL and function-call ID and writes a CSV and Markdown
table, provenance, and per-arm and combined PNG/PDF loss plots under
`/data/gaussian_comparisons/COMPARISON_NAME`. It checks input fingerprints and exact
validation/test identities, and checks that the 20x checkpoint reproduces saved validation
predictions within 0.1 token plus 0.1% relative tolerance before computing training metrics.
MAE and RMSE compare the Gaussian mean and observed length after clipping both to
`[1, cap]`; the signed gap is validation minus training. NLL is the uncensored,
constant-free Gaussian NLL in token units. Training metrics use final-model inference on
each arm's own training rows; loss plots show actual minibatch-window averages over
fractional epochs, not final-model training NLL. A one-epoch run has no later epochs to plot.

For a fixed-epoch rerun of all three arms, including automatic held-out evaluation and
comparison, submit a unique batch name:

```bash
python -m scripts.modal_gaussian_batch --batch-id BATCH_NAME --epochs 20
modal volume get lenrank-qwen-data gaussian_batches/BATCH_NAME/status.json -
```

The detached batch writes distinct run IDs `BATCH_NAME-1x`, `BATCH_NAME-4x`, and
`BATCH_NAME-20x`, then writes the comparison under
`/data/gaussian_comparisons/BATCH_NAME`. Check the batch and individual run status files
and the printed Modal log command for progress or failures. Each epoch evaluates validation
and commits a recoverable model, optimizer, scheduler, scaler, random-state and log checkpoint.
The comparison also plots validation NLL by epoch. Automatic test evaluation is for a
preselected configuration, not for selecting hyperparameters on the test set.

All new Gaussian runs, including local runs without `--save_model`, retain an
inference-ready model after each completed epoch at `epochs/epoch-0001/model.pt`,
`epochs/epoch-0002/model.pt`, and so on. These files are separate from the latest
resumable `training_checkpoint.pt`; `--save_model` still controls the final `model.pt`.
Partial epochs are not saved as completed epochs. Each retained model adds approximately
one model's weight size to storage. Existing runs do not acquire earlier epoch models.

For example, retrieve one model and use it for validation inference:

```bash
mkdir -p local-run/epochs/epoch-0005
modal volume get lenrank-qwen-data gaussian_runs/RUN_ID/epochs/epoch-0005/model.pt local-run/epochs/epoch-0005/model.pt
python -m lenrank.predict_gaussian --run_dir local-run/epochs/epoch-0005 --data_dir data/qwen/arm_1x --split val
```

Use the matching arm data and select epochs using validation, not test. Inference refuses
to overwrite existing prediction files. On resume, an existing epoch model is reused only
if its metadata and weights match the replay; a conflicting snapshot is left untouched
and reported as an error.

To stop at the next epoch boundary and evaluate that checkpoint, request a graceful stop
for each run separately:

```bash
python -m scripts.modal_gaussian_train stop --run-id RUN_ID
```

The stopped run is finalized and evaluated, and the other arms continue. Its completed
epoch count and early-stop flag appear in the comparison. If a worker is forcibly interrupted
before finalization, once it has stopped resume from its last committed epoch with
`python -m scripts.modal_gaussian_train resume --run-id RUN_ID`; never resume while the
original worker is still running. Resume checks the configuration, data, code and checkpoint
runtime. Forcibly interrupted runs are not evaluated on test until resumed and finished. If
a batch was interrupted, compare its completed runs with `modal_gaussian_compare` after they
all finish; the interrupted batch coordinator does not restart automatically. A forced app
stop may discard work since the last committed epoch.

## Visualizing training response lengths

With the prepared arms available locally, plot the same nine randomly sampled 20x training
prompts in all three arms:

```bash
python -m lenrank.gen.plot_lengths --arms_dir data/qwen --out_dir results/response_lengths --seed 0 --bin_width 64
```

Add `--resample_panel 5` to replace only the fifth prompt from that seed's original selection,
leaving the other eight unchanged. The replacement excludes all nine original prompts and is
reproducible with the same seed and panel number.

For Modal-prepared data, first download each training split, for example
`modal volume get lenrank-qwen-data qwen_arms_v1/arm_20x/train.parquet data/qwen/arm_20x/train.parquet`
(repeat for `arm_1x` and `arm_4x`, creating their local directories first).
The command verifies that all 20x prompts exist in the smaller arms and that sampled
responses are nested. It writes one 3x3 histogram grid and one 3x3 horizontal box-plot grid
per arm, in PNG/PDF, plus `response_lengths.pdf` containing all six grids and full prompt
text. `sampled_prompts.json` records the seed, ordered prompt hashes, full text and bin edges;
`sampled_responses.csv` contains the plotted observations. Each panel is labeled by prompt
number; full prompt text appears only on the combined PDF's prompt-reference pages.

Histograms show response **counts**, not density or cumulative counts. The default buckets
are 64 tokens wide; set `--bin_width 1` for individual-token counts. All prompts and arms use
identical bucket edges and a shared token axis starting at zero, including the box plots.
Box plots include individual observations and mark
capped responses with red crosses. The 1x panels have just one response, so their collapsed
boxes do not imply low uncertainty. Arms reuse responses and are not independent samples;
cap-hit lengths are lower bounds, not uncensored response lengths.

The [distribution experiment notes](experiments/response-length-distributions.md) record
the decision to ignore the upper cap in the initial family-fitting experiment, its
limitations, descriptive results, and the planned consolidation with the ablation log.

## Log-normal neural experiment

`--loss lognormal` predicts the location and standard deviation of natural-log length.
It minimizes uncensored token-space NLL (including the log-length Jacobian, omitting only
the common Gaussian normalization constant). All lengths, including 2,048-token responses,
are exact observations. Exported predictions and quantiles are not clipped. By default,
validation selects the best epoch by analytic full-support CRPS. Opt into
`--lognormal_eval_policy cap_aware` to select and evaluate with CRPS integrated over
[1, 2048], using the historical censor-flag convention. This does not change the
uncensored likelihood or add a model. Coverage and tail diagnostics follow the selected
evaluation policy; mixed full-support/cap-aware comparisons are rejected.

The manual-only study uses the exact prepared data fingerprints and common settings from
[PR #1](https://github.com/sameer-h/cs230-llm-length-rank/pull/1), with 1x/4x/20x arms,
seeds 0/1/2, and ten epochs per run. It retains every completed epoch, the selected model,
and resumable state. The original launch request and GitHub workflow are unchanged.

```bash
# Validate and print only: no remote calls.
python -m scripts.modal_lognormal_study --request experiments/lognormal_arms_launch.json
# Explicitly launch nine T4 runs, detached.
python -m scripts.modal_lognormal_study --request experiments/lognormal_arms_launch.json --launch
```

The separate `experiments/lognormal_arms_v2_launch.json` request uses the larger v2
dataset (160,000 training responses per arm), the same validation/test splits, capped
CRPS selection, and nine A10 runs (three arms, seeds 0/1/2, ten epochs):

```bash
python -m scripts.modal_lognormal_study --request experiments/lognormal_arms_v2_launch.json
python -m scripts.modal_lognormal_study --request experiments/lognormal_arms_v2_launch.json --launch
```

The launch receipt is `results/arm_studies/<study>/launch.json`. On `lenrank-qwen-data`,
`arm_studies/<study>/` holds status, request, exact source snapshot (`source.zip`) and final
analysis; `arm_runs/<study>/lognormal-<arm>-s<seed>/` holds predictions, logs, selected
`model.pt`, `training_checkpoint.pt`, and `epochs/epoch-NNNN/model.pt`. Snapshot storage
and all requested data fingerprints are checked before GPU workers start. Do not resubmit
while an earlier attempt is active.

Saved selected/epoch models support explicit-split inference without overwriting outputs:

```bash
python -m lenrank.predict_parametric --run_dir RUN_OR_EPOCH_DIR --data_dir ARM_DIR --split test
```

## Data schema

- `data/processed/{train,val,test}.parquet`: `conversation_id`, `model`, `prompt`, `prompt_hash`,
  `prompt_len`, `resp_len` (GPT-2 tokens of the logged reply).
- `data/qwen_gen/<stage>/chunk_*.parquet`: one row per generated response: `prompt_hash`, `split`,
  `stage`, `rank`, `sample_idx`, `prompt_len_qwen`, `input_len`, `resp_len`, `finish_reason`,
  `censored`, `response`.
- `data/qwen/arm_{1x,4x,20x}/{train,val,test}.parquet`: the processed schema plus `censored` and
  `sample_idx`; val and test are identical across arms.
- `results/preds/<run>/{val,test}.parquet`: `conversation_id`, `model`, `prompt_len`, `resp_len`,
  `score`, and for distributional runs `pred_mean`, `pred_median`, `pred_q05` ... `pred_q95` plus
  `<split>_probs.npy` (64 bin probabilities per row).

## Resources and references

- Data: LMSYS-Chat-1M (Zheng et al., ICLR 2024), used under its license; not redistributed here.
- Generator: Qwen2.5-1.5B-Instruct (Qwen Team, 2024) served with vLLM (Kwon et al., SOSP 2023).
- Encoder: DistilBERT (Sanh et al., 2019) via Hugging Face Transformers (Wolf et al., 2020).
- Scoring: CRPS and proper scoring rules (Gneiting and Raftery, JASA 2007).
- Baselines: L1 regression as in SSJF (Qiu et al., 2024), ListMLE as in Fu et al. (NeurIPS 2024),
  TIE (Zheng et al., 2026).
- Scheduling: Gittins index in the M/G/1 queue (Aalto, Ayesta and Righter, 2009); fairness
  classification (Wierman and Harchol-Balter, SIGMETRICS 2003).
- Libraries: PyTorch, Transformers, vLLM, scikit-learn, NumPy, SciPy, pandas, PyArrow, matplotlib.
