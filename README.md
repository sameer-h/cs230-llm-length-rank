# Learning Calibrated Response-Length Distributions for Fair LLM Scheduling

CS230 (Stanford, Autumn 2026) project by Sameer Hussain and Shannon Komguem.

LLM servers that answer requests first-come-first-served make short requests wait behind long
ones. We fine-tune a DistilBERT encoder to output a calibrated distribution over a prompt's
response length: probabilities over 64 log-spaced length bins, trained with a censored negative
log-likelihood. We study (1) how to spend a fixed budget of 40,000 generations on training it
(40,000 prompts x 1 response, 10,000 x 4, or 2,000 x 20), and (2) a preemptive scheduler that uses
the predicted distribution (Gittins index) with a per-request fairness deadline.

Labels come from Qwen2.5-1.5B-Instruct answering English first-turn LMSYS-Chat-1M prompts in vLLM
(default sampling, 2,048-token cap; capped responses are censored). The logged LMSYS replies (one
per prompt) serve as an additional single-draw testbed.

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

Generation additionally needs vLLM on a CUDA GPU (`pip install vllm`); without it,
`lenrank.gen.generate --backend auto` falls back to Hugging Face `generate`, which is much slower.

## Running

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
| `qwen_train`, `qwen_eval` | Distribution head and baselines on one arm (`ARM`), scored on the 1,000 x 20 test set |
| `extras` | Cheap reference predictors (prompt length, TF-IDF, random, oracle) |

Every stage skips finished work, so rerunning after an interruption resumes. Paths and settings
are environment variables listed at the top of the script (`DATA_DIR`, `RESULTS_DIR`, `GEN_DIR`,
`ARMS_DIR`, `MAX_TRAIN`, `CAP`, ...). On Google Colab, open `notebooks/colab_milestone_v2.ipynb`.

Tests (offline, CPU, about 20 s): `python -m pytest -q`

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
