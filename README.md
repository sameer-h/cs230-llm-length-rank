# Learning to Rank LLM Requests by Response Length with a Latency-Aligned Loss

CS230 (Stanford, Autumn 2026) project by Sameer Hussain and Shannon.

LLM servers usually answer requests first-come-first-served, so a short question waits behind
a long essay. Serving short requests first fixes this, but response length is unknown until
generation ends. We fine-tune a DistilBERT encoder to score prompts by expected response
length and serve the lowest score first. The contribution is a pairwise logistic loss whose
pair weights are the length gap |L_i - L_j|, which is exactly the extra waiting a shortest-first
batch schedule pays for misordering that pair.

## Repository layout

```
lenrank/
  data/prepare.py      LMSYS-Chat-1M -> filtered, labeled, deduplicated splits
  data/analyze.py      per-model length stats, generation caps, label-noise ceiling, cross-model correlation
  data/synthetic.py    small fake dataset with the LMSYS schema (tests and smoke runs)
  data/dataset.py      PyTorch dataset and dynamic-padding collate
  models/encoder.py    DistilBERT encoder + pooling + linear head
  losses.py            MSE on log length, 10-bucket classification, ListMLE, pairwise, latency-weighted pairwise
  train.py             training loop (CUDA / Apple MPS / CPU); writes predictions and logs
  baselines.py         prompt-length regression, TF-IDF ridge, random, oracle
  metrics.py           Kendall tau-b, pairwise and length-weighted pairwise accuracy, batch regret
  sim/simulator.py     discrete-event single-server queue (FCFS, predicted-shortest-first, oracle)
  evaluate.py          ranking metrics + simulated latency + paired bootstrap + figures
  select_models.py     most frequent answering models in the training split
scripts/run_milestone.sh   end-to-end pipeline, resumable by stage
notebooks/colab_milestone.ipynb   runs the pipeline on a Colab GPU, results to Google Drive
tests/                 pytest suite (runs offline on tiny random models)
milestone/             LaTeX milestone (CS230 template)
```

## Setup

```bash
conda create -n cs230 python=3.11 -y && conda activate cs230
pip install -r requirements.txt
hf auth login   # read token; accept the dataset license first:
                # https://huggingface.co/datasets/lmsys/lmsys-chat-1m
```

## Running

Everything runs through one script. Each stage skips work that already exists, so rerunning
after an interruption resumes where it stopped.

```bash
bash scripts/run_milestone.sh all          # or: prep | analyze | baselines | train | eval
```

Useful settings (environment variables): `DATA_DIR`, `RESULTS_DIR`, `MAX_TRAIN` (training
prompts per DistilBERT run, default 100000), `BATCH`, `EPOCHS`, `LOSSES`, `TOP_K`.
On Google Colab, open `notebooks/colab_milestone.ipynb`; it stores data and results on Drive.

Individual steps, for reference:

```bash
python -m lenrank.data.prepare --source hf --out_dir data/processed
python -m lenrank.data.analyze --data_dir data/processed --out_dir results/analysis
python -m lenrank.baselines --data_dir data/processed --models vicuna-13b \
    --methods prompt_len_lr tfidf_ridge random oracle --out_dir results/preds
python -m lenrank.train --data_dir data/processed --models vicuna-13b \
    --loss pairwise_weighted --run_name db_pairwise_weighted --out_dir results/preds
python -m lenrank.evaluate --preds_dir results/preds --model vicuna-13b \
    --runs random prompt_len_lr tfidf_ridge db_listmle db_pairwise_weighted \
    --compare db_pairwise_weighted:db_listmle --out_dir results/eval
```

Tests (offline, CPU, about a minute): `python -m pytest -q`

## Data schema

`data/processed/{train,val,test}.parquet`: `conversation_id`, `model`, `prompt`,
`prompt_hash` (sha1 of the normalized prompt), `prompt_len`, `resp_len` (GPT-2 tokens of the
first reply). Splits are assigned by prompt hash, so a prompt never appears in two splits.

`results/preds/<run>/{val,test}.parquet`: `conversation_id`, `model`, `prompt_len`,
`resp_len`, `score` (higher score means a longer predicted response).

## Resources and references

- Data: LMSYS-Chat-1M (Zheng et al., ICLR 2024), used under its license; not redistributed here.
- Encoder: DistilBERT (Sanh et al., 2019) via Hugging Face Transformers (Wolf et al., 2020).
- Label tokenizer: GPT-2 (Radford et al., 2019).
- Baselines follow S3 (Jin et al., NeurIPS 2023), Fu et al. (NeurIPS 2024, ListMLE) and
  SSJF (Qiu et al., 2024); pairwise loss from RankNet (Burges et al., ICML 2005).
- Libraries: PyTorch, Transformers, scikit-learn, NumPy, SciPy, pandas, PyArrow, matplotlib.
