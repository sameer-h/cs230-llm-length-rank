# Learning Calibrated Response-Length Distributions for Fair LLM Scheduling

CS230 project proposal (v2). Category: Natural Language Processing.
Team: Sameer Hussain (sameerh@stanford.edu), Shannon Komguem (skomguem@stanford.edu)

This version replaces our first proposal ("Learning to Rank LLM Requests by Response Length with a
Latency-Aligned Loss"), which we revised after TA feedback. For progress against this plan, see the
Status section of the [README](README.md).

## 1 Problem Description

LLM servers that answer requests first-come-first-served make short requests wait behind long ones. Prior work serves predicted-shortest requests first, using a length rank [5] or point estimate [8, 10]; TIE [15] and ProD [13] predict length distributions but need many generations per training prompt. A queueing fact frames our project: on a single server without preemption, ordering by expected length already minimizes mean waiting time [4], so a full distribution pays off mainly through preemption [1, 6] or tail and fairness control. The input to our algorithm is a prompt; a fine-tuned encoder outputs a calibrated distribution over its response length. We contribute (1) a study of how to spend a fixed generation budget on training it, and (2) a preemptive scheduler that uses predicted quantiles to hold every length decile within a standard fairness bound [14].

## 2 Challenges

Real logs hold one response per prompt, a single draw from the distribution we want, yet proper scoring rules [7] learn from such draws. Lengths are heavy-tailed and capped, so some labels are censored. Preemption is not free: the evicted request recomputes its cache. Shortest-first is nearly fair to long requests at moderate load [2], so the risk lies at high load and under mispredictions. Our simulator ignores prefill-decode interference [3].

## 3 Dataset

We take English first-turn prompts from LMSYS-Chat-1M [16] and answer them with Qwen2.5-1.5B-Instruct [11] in vLLM [9] (default sampling, 2,048-token cap), so labels come from the model being scheduled. A fixed training budget of 40,000 generations is split three ways: 40,000 prompts x 1 response, 10,000 x 4 and 2,000 x 20. Testing uses 1,000 held-out prompts x 20. Nested, that is 122,000 generations, about 3-11 GPU-hours (under $15 on AWS).

## 4 Preprocessing

We drop empty, error and duplicate prompts, count tokens with the model's tokenizer, and flag capped responses as censored. On the test set we split length variance into between-prompt signal and within-prompt noise, the ceiling for any predictor.

## 5 Learning Method

A DistilBERT [12] encoder feeds a head giving probabilities $p_\theta(b \mid x)$ over 64 log-spaced length bins, trained on all responses $y_{ij}$ to prompts $x_i$ with the censored negative log-likelihood

$$
\mathcal{L}(\theta) = -\sum_{i,j} \Big[ (1 - c_{ij}) \log p_\theta\big(b(y_{ij}) \mid x_i\big) + c_{ij} \log P_\theta\big(Y \ge y_{\max} \mid x_i\big) \Big]
$$

where $c_{ij}$ marks capped responses. Baselines share the encoder: TIE's regression onto per-prompt log-t parameters fit from 20 responses [15], L1 regression [10], and ListMLE ranking [5].

The scheduler preempts by Gittins index [1], computed from the remaining-length distribution, which updates as tokens are generated without rerunning the predictor [6]. For fairness, each request's deadline is $S/(1-\rho)$ times its predicted 90th-percentile service time at load $\rho$; a request about to miss it runs next.

## 6 Evaluation

For prediction we report continuous ranked probability score (CRPS), 90% interval coverage and Kendall's tau of the predicted mean, plotted against responses per prompt. For scheduling, a continuous-batching simulator draws Poisson arrivals and true lengths from each test prompt's 20 responses, and charges recompute time on preemption. We compare first-come-first-served, non-preemptive ordering by the L1 prediction, TIE with waiting-time decay [15], LTR with its starvation counter [5], and our scheduler across $S$, at loads from 50% to 95%. We report mean and p90 latency, and expected slowdown per length decile against the $1/(1-\rho)$ line, which processor sharing gives every request [14]. Success means the best budget split beats TIE's 20-response regression in CRPS, and our scheduler cuts mean latency below L1 ordering while every decile stays at or under the line.

## References

1. S. Aalto, U. Ayesta, R. Righter. On the Gittins index in the M/G/1 queue. Queueing Systems 63:437-458, 2009.
2. N. Bansal, M. Harchol-Balter. Analysis of SRPT scheduling: Investigating unfairness. ACM SIGMETRICS, 2001.
3. A. Bari, P. Hegde, G. de Veciana. Optimal scheduling algorithms for LLM inference: Theory and practice. arXiv:2508.01002, 2025.
4. D. R. Cox, W. L. Smith. Queues. Methuen, 1961.
5. Y. Fu, S. Zhu, R. Su, A. Qiao, I. Stoica, H. Zhang. Efficient LLM scheduling by learning to rank. NeurIPS 2024.
6. Z. Gan et al. SageSched: Efficient LLM scheduling confronting demand uncertainty and hybridity. arXiv:2603.07917, 2026.
7. T. Gneiting, A. E. Raftery. Strictly proper scoring rules, prediction, and estimation. JASA 102(477):359-378, 2007.
8. Y. Jin et al. S3: Increasing GPU utilization during generative inference for higher throughput. NeurIPS 2023.
9. W. Kwon et al. Efficient memory management for large language model serving with PagedAttention. SOSP 2023.
10. H. Qiu et al. Efficient interactive LLM serving with proxy model-based sequence length prediction. arXiv:2404.08509, 2024.
11. Qwen Team. Qwen2.5 technical report. arXiv:2412.15115, 2024.
12. V. Sanh, L. Debut, J. Chaumond, T. Wolf. DistilBERT, a distilled version of BERT. arXiv:1910.01108, 2019.
13. J. Wang et al. Robust length prediction: A perspective from heavy-tailed prompt-conditioned distributions. arXiv:2604.07931, 2026.
14. A. Wierman, M. Harchol-Balter. Classifying scheduling policies with respect to unfairness in an M/GI/1. ACM SIGMETRICS, 2003.
15. H. Zheng et al. Scheduling LLM inference with uncertainty-aware output length predictions. arXiv:2604.00499, 2026.
16. L. Zheng et al. LMSYS-Chat-1M: A large-scale real-world LLM conversation dataset. ICLR 2024.
