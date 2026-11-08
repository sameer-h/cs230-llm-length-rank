# CS230 Project Proposal — Learning to Predict LLM Response Lengths

Oct 6, 2026 · @Sameer Hussain

**Title:** Learning to Rank LLM Requests by Response Length with a Latency-Aligned Loss

**Category:** Natural Language Processing

**Team:** Sameer Hussain (SUNet ID: \[your SUNet ID\])

## Problem Description

LLM servers usually answer requests first-come-first-served, so a quick question queued behind a 2,000-token essay waits for the whole essay. Serving short requests first fixes this, but response length is unknown until generation ends. The input is a user prompt and the name of the answering LLM; a fine-tuned transformer encoder outputs a score ranking prompts by expected response length, which a scheduler uses to serve short requests first. Our contribution is a training loss aligned with the latency the scheduler pays.

## Challenges

The main challenge is label noise: resampling a prompt changes its response length, so we learn a ranking rather than exact lengths. Length also depends on the answering LLM, so predictors may not transfer. Finally, the predictor must be far cheaper than the LLM it schedules.

## Dataset

[LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) \[1\]: one million real conversations with 25 LLMs, public on Hugging Face under a click-through license. Each conversation names the answering model, so labels are free: the reply's token count. We expect hundreds of thousands of pairs from the 4–6 most-used models, split 80/10/10 by conversation, with held-out models for transfer tests.

## Preprocessing

We keep English first turns, drop empty or error replies, and remove duplicate prompts before splitting so common greetings cannot leak. Reply lengths are counted with one fixed tokenizer so labels are comparable across models. Prompts are truncated to 512 tokens.

## Learning Method

A DistilBERT encoder with a linear head maps prompt x\_i to a score s\_i. If n waiting requests are served one at a time, shortest-first minimizes total waiting time, and any other order adds exactly the sum of |L\_i − L\_j| over the pairs it misorders. Existing objectives ignore how far apart two lengths are: Kendall's tau, ListMLE \[3\] and bucket classification \[2\] count misordering 300 and 310 tokens like 50 and 2,000. Fu et al. \[3\] note that equal tau can hide a 1.8x latency gap, yet still train on a tau-aligned loss. We minimize a latency-weighted pairwise loss over batch pairs with L\_i < L\_j:

```latex
\mathcal{L}(\theta) = \sum_{(i,j):\,L_i<L_j} w_{ij}\,\log\left(1+e^{s_i - s_j}\right), \qquad w_{ij} = \frac{L_j - L_i}{\sum_{(k,l):\,L_k<L_l} (L_l - L_k)}
```

Setting w\_ij = 1 recovers the standard pairwise loss, isolating the weighting's effect. We also test cross-model transfer, comparing per-model predictors with one conditioned on the model name. Baselines: prompt-length linear regression, MSE on log length, 10-bucket classification \[2\], ListMLE \[3\], and an oracle. We use AdamW and Hugging Face Transformers; losses, training loop and simulator are ours. Zheng et al. \[4\] instead let the LLM predict its own length.

## Evaluation

Primary metric: mean and p90 latency in a discrete-event simulator of one server with Poisson arrivals and service time proportional to true length, for first-come-first-served, each loss's predicted-shortest-first, and the oracle, across loads. Secondary: Kendall's tau-b and length-weighted pairwise accuracy on held-out prompts. Fu et al. report tau 0.62 (ListMLE) versus 0.17 (buckets) on LMSYS prompts with Llama-3-70B replies; we re-measure both on ours. Plots: latency versus load and a train-model × test-model transfer matrix. Success means the weighted loss lowers mean latency versus ListMLE, with a paired bootstrap 95% interval excluding zero.

## References

1. L. Zheng et al. [LMSYS-Chat-1M: A Large-Scale Real-World LLM Conversation Dataset](https://arxiv.org/abs/2309.11998). ICLR 2024.
2. Y. Jin et al. [S³: Increasing GPU Utilization during Generative Inference for Higher Throughput](https://arxiv.org/abs/2306.06000). NeurIPS 2023.
3. Y. Fu et al. [Efficient LLM Scheduling by Learning to Rank](https://arxiv.org/abs/2408.15792). NeurIPS 2024.
4. Z. Zheng et al. [Response Length Perception and Sequence Scheduling: An LLM-Empowered LLM Inference Pipeline](https://arxiv.org/abs/2305.13144). NeurIPS 2023.
