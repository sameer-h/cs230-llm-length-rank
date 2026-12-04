# Learning Calibrated Response-Length Distributions for Fair LLM Scheduling

CS230 final project (Stanford, Autumn 2026) by Sameer Hussain and Shannon Komguem.

An LLM server cannot know how long a response will be until it has generated it, so short requests
wait behind long ones. We fine-tune DistilBERT to predict a distribution over response length from
the prompt, and study two questions:

1. With a fixed budget of training generations, is it better to collect one response for many
   prompts or several responses for fewer prompts?
2. Does a preemptive scheduler do better with the predicted distribution than with a single
   predicted length?

Labels come from Qwen2.5-1.5B-Instruct answering English first-turn prompts from LMSYS-Chat-1M in
vLLM, capped at 2,048 tokens. The project plan is in [PROPOSAL.md](PROPOSAL.md).

## Repository layout

```
lenrank/                 library code
  data/                  LMSYS preparation, dataset and collate, synthetic data for tests
  gen/                   Qwen generation, training-set construction, length plots
  models/encoder.py      DistilBERT encoder, pooling and output head
  train.py               training loop for every head
  dist.py                64-bin head: bins, censored NLL, quantiles, capped CRPS
  gaussian.py, lognormal.py, logt.py   Gaussian, log-normal and TIE (log-t) heads
  losses.py, metrics.py  L1, ListMLE and other losses; Kendall tau and ranking metrics
  eval_dist.py           CRPS, coverage, NLL and Kendall tau for saved predictions
  arms_study.py          compares heads and training sets with paired bootstrap intervals
  sim/                   continuous-batching simulator, Gittins rank, single-server queue
  sched_study.py         scheduling study: workloads, policies, latency and fairness metrics
  cap_sched.py           standalone scheduler for saved predictions (used for the censored heads)
scripts/                 Modal launchers (modal_*.py), tables and figures (figures/), error analysis
experiments/             launch requests; experiments/paper/ has one per study in the report
tests/                   pytest suite (offline, CPU, tiny random models)
docs/experiments.md      detailed notes for each pipeline
milestone/, notebooks/   milestone report and Colab notebook from the first half of the project
```

## Setup

```bash
conda create -n cs230 python=3.11 -y && conda activate cs230
pip install -r requirements.txt
python -m pytest -q        # about two minutes on CPU
```

Training, generation and scheduling ran on [Modal](https://modal.com). To launch them you also need:

```bash
pip install -r requirements-modal.txt
modal setup
```

and a Modal Secret named `huggingface-secret` holding an `HF_TOKEN` for an account that has accepted
the [LMSYS-Chat-1M license](https://huggingface.co/datasets/lmsys/lmsys-chat-1m).

## Reproducing the report

Every job reads and writes the Modal Volume `lenrank-qwen-data`. The files in
[experiments/paper/](experiments/paper/) are the exact requests we launched, one per study.

### 1. Data

```bash
modal volume create lenrank-qwen-data --version=2
modal run scripts/modal_prepare.py                 # LMSYS splits
python -m scripts.modal_generate --stages "test val train_l1 train_l4 train_l20"
modal run scripts/modal_gaussian_prepare.py        # 40,000-budget training sets (qwen_arms_v1)
python -m scripts.modal_scale_up --request experiments/paper/scale-up.json
```

The last command generates the 160,000-budget training sets (`qwen_arms_v2`) and measures the
recompute cost used by the simulator (`cost_measurement/result.json`, c = 0.015).

### 2. Predictors

| Predictors | Command |
| --- | --- |
| 64-bin, Gaussian, L1 | `python -m scripts.modal_arms_study --request experiments/paper/arms-v1.json` (40,000 budget), `arms-v2.json` (160,000) |
| TIE | the same launcher with `arms-v1-tie.json`, `arms-v2-tie.json` |
| ListMLE ranker | the same launcher with `ltr-v1.json`, `ltr-v2.json` |
| Metrics and bootstrap intervals | the same launcher with `arms-v1-analyze.json`, `arms-v2-analyze.json` |
| Dropout study | the same launcher with `drop-v2-d00.json`, `drop-v2-d02.json`, `drop-v2-d03.json`, `drop-v2-h05.json` |
| Log-normal | `python -m scripts.modal_lognormal_study --request experiments/lognormal_arms_launch.json --launch` (40,000), `lognormal_arms_v2_launch.json` (160,000) |
| Censored Gaussian and log-normal | `python -m scripts.modal_cap_experiments train --receipt cap-launch.json` (settings in `experiments/cap_train.json`). The censored log-normal runs in the report were relaunched with `--head lognormal_censored --study cap-aware-v2-lognormal-main-20261202` |

### 3. Scheduling

```bash
python -m scripts.modal_sched_study --request experiments/paper/sched-v2.json
python -m scripts.modal_sched_study --request experiments/paper/sched-v2-lognormal.json
python -m scripts.modal_cap_experiments schedule --request experiments/cap_sched.json \
  --policies gittins --output NEW_OUTPUT_NAME
```

`sched-v2` covers every policy, recompute cost and slot count. The second study adds the log-normal
head and the third adds the censored heads, both on the same workloads.

### 4. Tables and figures

```bash
for s in arms-v1 arms-v2 lognormal-arms-v1-10ep lognormal-arms-v2-10ep-capcrps; do
  modal volume get lenrank-qwen-data /arm_studies/$s/analysis results/$s
done
for s in sched-v2 sched-v2-lognormal; do
  modal volume get lenrank-qwen-data /sched_studies/$s/analysis results/$s
done
python -m scripts.figures.paper_tables \
  --small results/arms-v1 results/lognormal-arms-v1-10ep \
  --large results/arms-v2 results/lognormal-arms-v2-10ep-capcrps \
  --sched results/sched-v2 results/sched-v2-lognormal --out tables
python -m scripts.figures.paper_figures \
  --arms results/arms-v2 --arms_small results/arms-v1 \
  --sched results/sched-v2/summary.csv results/sched-v2-lognormal/summary.csv \
  --also gittins_lognormal_1x --out figures
```

The tables in the report were then edited by hand in LaTeX (row labels and grouping). The
response-length figure and the validation error analysis come from `lenrank.gen.plot_lengths` and
`scripts.analyze_prompt_errors`; see [docs/experiments.md](docs/experiments.md).

### Where each result comes from

| In the report | Studies |
| --- | --- |
| Prediction tables | `arms-v1`, `arms-v1-tie`, `arms-v2`, `arms-v2-tie`, `lognormal-arms-v1-10ep`, `lognormal-arms-v2-10ep-capcrps`, `cap-aware-v2-20261202`, `cap-aware-v2-lognormal-main-20261202` |
| Dropout table | `arms-v2` (dropout 0.1), `drop-v2-d00`, `drop-v2-d02`, `drop-v2-d03`, `drop-v2-h05` |
| Scheduling tables and figures | `sched-v2`, `sched-v2-lognormal`, and the censored-head run from `experiments/cap_sched.json` |
| Scheduling with 40,000-budget predictors | `sched-v1-cost` |
| Recompute cost | `scale-up.json` (`measure_cost`) |

## What is pinned and what is not

- Training seeds are 0, 1 and 2; arrival seeds are 100 to 104; generation is seeded.
- Checkpoints are selected on the validation set only. The test set is scored once.
- `experiments/cap_train.json` and the log-normal requests pin the SHA-256 of every data split and
  the DistilBERT revision. The other requests name their data by Volume path.
- `requirements.txt` and the Modal images give minimum library versions, not exact ones, except
  vLLM 0.19.0 for generation. Other versions or GPUs can change the numbers slightly.
- The 40,000-budget predictors were trained on a T4 in fp16. The launcher now uses an A10G, as the
  160,000-budget runs did.
- The dataset is not in the repository (LMSYS license and course policy). The generated responses
  live on the Volume.
- The `modal-*` GitHub workflows launch a study when its launch file changes on the `arms-study`
  branch. From `main`, run the launchers by hand as shown above.
- Tests run on every pull request (`.github/workflows/tests.yml`).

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
