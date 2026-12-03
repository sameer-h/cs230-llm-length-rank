# Response-length distribution experiment notes

## Status and scope

Recorded on 2026-11-30. Visualizations and descriptive statistics are complete;
distribution-family fitting and held-out comparisons have not been run. No best-fitting
family has been selected. The neural log-normal experiment below is separate from the
unexecuted within-prompt family-fitting comparison.

The goal is to select one useful distribution family across the 2,000 training prompts
in the 20x arm, with separate fitted parameters for each prompt. This is not a single
distribution fitted to all 40,000 pooled response lengths, nor an evaluation of an
encoder's ability to generalize to unseen prompts.

## Decision: ignore the upper generation cap for this experiment

**User-directed choice:** treat every recorded response length, including 2,048-token
responses, as an exact observation in the initial distribution-family comparison.
The actual generation limit remains 2,048 tokens; no responses are removed or regenerated.

For this analysis, use ordinary, uncensored likelihoods. Do not introduce upper
truncation, a survival-probability term, or a separate probability mass for hitting the
cap. Candidate distributions may assign probability above 2,048; do not silently clip
their predictions or renormalize them at that boundary. Lower-support constraints,
such as excluding negative lengths, are a separate modeling choice.

The motivation is to start with a simple comparison of the recorded service lengths
under the fixed generation policy, rather than infer how long responses would have
continued without that policy. This is an approximation, not a claim that the
generation cap has no effect on the observed distribution.

This decision applies to this exploratory distribution-family experiment and the
explicitly requested neural log-normal experiment below. It does not change legacy
training losses, generation settings, or other experiments.

## Data and completed descriptive results

- Source: Modal Volume `lenrank-qwen-data`, `qwen_arms_v1/arm_20x/train.parquet`.
- Local input: `data/qwen/arm_20x/train.parquet`.
- Input SHA-256: `ce7213206b9ebb94bcadb8912ecf3620b9895c0b06bb75ad4fa16c09d44d8a1f`.
- Baseline repository revision: `3c0b2579960d89f6c9c01028be44ff3bab01cf72`;
  the visualization code and these notes are subsequent work on this branch.
- The 1x and 4x training arms used in the figures come from the corresponding
  `qwen_arms_v1` directories. All 2,000 20x prompts also occur in those arms.
  Their repeated responses are nested, not independent samples across arms.

| Descriptive measurement | Observed value |
| --- | --- |
| Training prompts | 2,000 |
| Responses per prompt | 20 |
| Total responses | 40,000 |
| Recorded length range | 2 to 2,048 tokens |
| Censor-flagged responses at the cap | 597 (1.4925%) |
| Prompts with at least one cap hit | 149 (7.45%) |
| Prompts with all responses capped | 0 |
| Prompts with identical observed lengths for all 20 responses | 49 |

As an initial shape diagnostic, the 1,802 prompts with no cap hits and nonconstant
observed lengths have median bias-corrected sample skewness 0.527. Of these, 1,376
(76.36%) have positive skewness, 424 have negative skewness, and two have zero skewness.
These statistics use `scipy.stats.skew(..., bias=False)`. The exclusions apply only
to this descriptive skewness calculation, not to the proposed fitting experiment.
Twenty observations per prompt make individual skewness estimates noisy; these
numbers do not establish that a log-normal, Gamma, or other family is the best fit.

## Completed visualizations

Reproduce the current nine-prompt selection, including the replacement of prompt 5:

```bash
python -m lenrank.gen.plot_lengths \
  --arms_dir data/qwen --out_dir results/response_lengths \
  --seed 0 --bin_width 64 --resample_panel 5
```

Each arm has a 3x3 histogram grid and a 3x3 box-plot grid. All panels use 64-token
histogram buckets and a shared 0-to-2,112-token axis. Panels reference prompt numbers;
full prompt text is on the reference pages in the combined report.

Outputs, intentionally excluded from Git with other data/run outputs:

- `results/response_lengths/{1x,4x,20x}_{histogram,boxplot}.{png,pdf}`.
- `results/response_lengths/response_lengths.pdf`: all six figures and prompt text.
- `results/response_lengths/sampled_prompts.json`: ordered prompt hashes, full text,
  seed, replacement-panel setting, and bucket edges.
- `results/response_lengths/sampled_responses.csv`: the plotted observations.

The nine-prompt figures are exploratory illustrations, not evidence that a family
fits all 2,000 prompts.

## Proposed comparison protocol (not executed)

Compare positive-truncated Gaussian, log-normal, Gamma, and Weibull families, fitting
parameters separately for each prompt. Keep candidate definitions and regularization
fixed across prompts; in particular, nearly constant samples require nondegenerate
scale handling. Treat these families as continuous approximations to token counts
and use the same observation convention and token units for all candidates.

Use the same five within-prompt folds for every candidate: fit on 16 responses and
score four held-out responses in each fold. Vary only the distribution family;
hold the data, folds, fitting protocol, and evaluation definitions fixed.

The proposed primary comparison is upper-tail-weighted CRPS, using a threshold
defined by the training fold's 75th percentile. Score every held-out observation,
not only those exceeding that threshold. With the upper cap ignored, evaluate the
candidate tail above the threshold without imposing 2,048 as its integration limit.
Also report ordinary uncensored held-out NLL, overall CRPS, and 90th-percentile
pinball loss. Do not apply a cap-specific score in this initial comparison.

Average held-out scores within each prompt and then across prompts. Report paired
bootstrap confidence intervals over prompts and the fraction of prompts won by
each family. Record failed fits explicitly; do not silently omit difficult prompts.
No numerical results for this comparison are available yet.

## Limitations and possible later ablation

Ignoring the cap does not reproduce the pile-up at 2,048 or guarantee bounded
predictions. Cap-hit observations can alter fitted tail shape and family rankings,
especially for the 149 affected prompts, even though their aggregate response share
is small. The analysis cannot identify the natural response-length distribution
beyond the generation limit. Constant and nearly constant samples also make
continuous-density fitting unstable without regularization.

A later, separate ablation could repeat the same held-out comparison with explicitly
capped distributions or a censor-aware likelihood. That ablation is not part of the
current decision and has not been run.

## Draft wording for the paper

For the initial response-length distribution-family comparison, we treat recorded
token counts as exact observations, including responses stopped at the 2,048-token
generation limit. We fit ordinary uncensored distributions without an upper
truncation or a cap-specific probability mass. This simplifies comparison of
observed lengths under a fixed generation policy, but does not model the boundary
pile-up and permits predicted lengths above the generation limit. Consequently,
tail-shape estimates and family rankings may be affected by cap-hit responses and
should not be interpreted as estimates of uncapped generation behavior.

## Neural log-normal objective experiment

**Status (2026-12-01):** completed. All nine runs trained ten epochs, selected
models by validation CRPS, and completed test evaluation and study analysis.
The coordinator recorded completion at `2026-12-01T16:27:49Z` with no failures.
These results do not establish a best-fitting distribution family.

Launch provenance:

- Submitted at `2026-12-01T15:05:05Z`; study `lognormal-arms-v1-10ep`.
- [Modal app `ap-qzOkiu5LXkyHGI8SQcYXkR`](https://modal.com/id/ap-qzOkiu5LXkyHGI8SQcYXkR).
- Coordinator call `fc-01M8S26MMC1S43FFD1QYME65D2`.
- Source SHA-256 `b4bac42d71a55eee4dd48aca4612cebafad13a9dae9595ef8f1d5232e48824ce`.
- Git HEAD `0c7ae7c98eab7437d7d3d5dfd24fd5769404f558` plus uncommitted implementation
  changes; `source.zip` on the Volume preserves the exact submitted source and request.
- Durable status: `arm_studies/lognormal-arms-v1-10ep/status.json`; as of
  `2026-12-01T15:05:17Z`, preflight passed, nine calls were recorded, none had
  finished, and no failures had been recorded.
- GPU startup confirmed in app logs at `2026-12-01T15:05:58Z` for
  `lognormal-1x-s0`: CUDA, fp16+GradScaler, 40,000/4,000/20,000 train/val/test
  rows, 1,250 steps per epoch, 12,500 total steps. Other calls were still starting;
  submission of nine calls does not mean all nine train concurrently.

This is a prompt-to-distribution neural predictor, not separate maximum-likelihood
fits to the repeated responses of each prompt. DistilBERT produces two outputs:
natural-log location `mu` and `sigma = softplus(raw_sigma) + 0.001`, in log-length
units. Initialize the head bias from training-only natural-log length statistics.
Minimize the per-response token-space objective:

```text
log(L) + log(sigma) + 0.5 * ((log(L) - mu) / sigma)^2
```

Keep the Jacobian `log(L)` in reported NLL; omit only the common `0.5*log(2*pi)`
constant, matching the Gaussian convention. Use the raw mean `exp(mu+sigma^2/2)`
for ranking and the raw median `exp(mu)`. Export specialized log-normal parameters
and uncapped quantiles; reject nonpositive labels and nonfinite numerical outputs.

The reference is [PR #1](https://github.com/sameer-h/cs230-llm-length-rank/pull/1),
merge revision `3c0b2579960d89f6c9c01028be44ff3bab01cf72`. Reuse
`lenrank-qwen-data/qwen_arms_v1`, Qwen2.5-1.5B-Instruct generations, all 40,000
training rows per arm (40,000x1; 10,000x4; 2,000x20), and the identical shared
1,000x4 validation and 1,000x20 test splits. Seeds 0/1/2 give nine runs.
`experiments/lognormal_arms_launch.json` pins all input SHA-256 values against
`arm_runs/arms-v1/dist-{1x,4x,20x}-s0/provenance.json`, not merely the preparation
report. Those original runs record source revision
`87347fe54f24e07b4cb5fb924335fef48ccf911a`.

Match the pinned `distilbert-base-uncased` revision
`12040accade4e8a0f71eabdb258fecc2e7e948be`, mean pooling, dropout 0.1, maximum
prompt length 512, batch size 32, AdamW learning rate 3e-5, weight decay 0.01,
warmup fraction 0.06, gradient clipping 1.0, T4 GPU and automatic precision.
Train ten epochs, patience ten, selecting the minimum validation CRPS. Retain
inference-ready epoch models, the selected model, and resumable training state.

Evaluation treats every label as exact and uses analytic full-support CRPS,
uncensored token-space NLL, ordinary central-interval coverage, raw 90th/95th
quantile pinball losses and prompt-level ranking diagnostics. Study summaries
aggregate seeds and use the existing paired prompt/seed bootstrap. Metadata labels
`exact_observations_full_support`; mixed comparisons with historical cap-aware
metrics are rejected. The ten-epoch budget also differs from the original
six-epoch study, so this is not a strictly single-variable historical comparison.
No older Gaussian or other baseline runs are included automatically.

The isolated launcher is `scripts/modal_lognormal_study.py`; default invocation
validates/prints only, while `--launch` explicitly submits work. The original
`.github/workflows/modal-arms-study.yml` and `experiments/arms_launch.json` remain
unchanged. That original workflow triggers only on pushes to `arms-study` changing
that original request, not on local pulls or arbitrary PR updates.

Outputs on the Volume are `arm_runs/lognormal-arms-v1-10ep/lognormal-<arm>-s<seed>/`
for checkpoints/predictions/logs and `arm_studies/lognormal-arms-v1-10ep/` for the
request, source archive, status and final analysis. The local launch receipt is
`results/arm_studies/lognormal-arms-v1-10ep/launch.json`. A failed run is recorded
explicitly; an incomplete grid is not summarized as a completed nine-run study.

Limitations: the cap is ignored by design, uncapped predictions may exceed the
physical service limit, continuous densities approximate discrete token counts,
and this experiment does not establish that log-normal is the best-fitting family.

### Completed validation results and the reported 83.7 benchmark

Primary scores retain the requested uncapped, exact-observation policy.

| Arm | Mean of each seed's best validation CRPS | Seed SD | Best common-epoch mean CRPS | Common epoch |
| --- | --- | --- | --- | --- |
| 1x | 94.1799 | 1.2938 | 95.9232 | 4 |
| 4x | 95.9528 | 0.5157 | 95.9528 | 3 |
| 20x | 105.3989 | 0.3705 | 105.6610 | 6 |

The first mean allows different selected epochs per seed; the common-epoch mean
averages all three seeds at each epoch and then chooses the lowest average.
Both conventions are recorded because "mean of three seeds, best epoch" can
refer to either. On 4x, the mean validation CRPS rises from 95.9528 at epoch 3
to 98.9760 at epoch 10, consistent with late-epoch overfitting.

The user reported a partner's 64-bin model benchmark of 83.7 validation CRPS.
The historical 64-bin metric integrates over [1, 2048] with cap-aware observation
handling, whereas the primary log-normal metric integrates over full support.
To avoid comparing different definitions, the already selected log-normal
validation predictions were also rescored offline under the baseline's cap-aware
definition, without retraining, changing the primary objective, or overwriting
the primary results.

| Arm | Cap-aware validation CRPS, mean of three selected models | Seed SD |
| --- | --- | --- |
| 1x | 93.8623 | 1.2902 |
| 4x | 95.6760 | 0.6091 |
| 20x | 105.0116 | 0.5714 |

None of these selected-model means beats 83.7; the lowest is about 10.16 tokens
higher. This is not a new search for the best epoch under the cap-aware metric:
the models were originally selected using full-support CRPS. Our 4x arm means
four responses per prompt at a fixed 40,000-response budget, not four times
the total training data.

Follow-up verification identified the reported benchmark in
`arm_studies/arms-v2/analysis/per_run.csv`: the 64-bin `dist-1x-s{0,1,2}` runs
average 83.7220 validation CRPS and all select epoch 2. Their saved metadata
records 160,000 training rows from `/data/qwen_arms_v2/arm_1x`, whereas our
log-normal runs use 40,000 rows from `qwen_arms_v1`, pinned to the PR #1 reference.
The newer dataset existed before our launch but was not used by this study.
Thus the numerical 93.8623-versus-83.7220 comparison is not a matched-training-budget
comparison and does not isolate the distribution/objective choice.

| Arm | v1 training prompts | v2 training prompts | Responses per prompt |
| --- | --- | --- | --- |
| 1x | 40,000 | 160,000 | 1 |
| 4x | 10,000 | 40,000 | 4 |
| 20x | 2,000 | 8,000 | 20 |

Every v2 arm contains 160,000 response rows, four times the v1 budget.
`qwen_arms_v2/arms_summary.json` reports complete prepared splits, and its
`cap_report.json` records unchanged validation/test output SHA-256 values:
4,000 validation rows and 20,000 test rows, shared with v1. A matched-budget
objective comparison requires a separate log-normal experiment on v2, with
a common evaluation/selection policy. The v2 follow-up below addresses this mismatch;
it does not retroactively change the completed v1 experiment.

Source outputs: Volume `arm_studies/lognormal-arms-v1-10ep/analysis/per_run.csv`
and `val_history.csv`, plus each run's `val.parquet`. The offline comparison is
`results/arm_studies/lognormal-arms-v1-10ep/validation_cap_aware_comparison.csv`.
All nine prediction files contain the same 4,000 validation row identities,
lengths and censor flags. Numerical rescoring uses the log-normal CDF, the
baseline's indicator convention, and a log-spaced trapezoid grid refined at the
original 64-bin boundaries; observation jumps are split exactly. Refining the
grid from 512 to 4,096 points changes each mean by at most 0.0077 tokens.

### v2 follow-up: ordinary log-normal model with capped CRPS

**Status:** launched; remote fingerprint/storage preflight passed and CUDA training
has started. All nine A10 calls were submitted without recorded failures.
No completed v2 result is available yet.

- Submitted: `2026-12-02T01:32:07Z`.
- Modal app: [ap-dnHfMFNftk6lgyIHf07lDI](https://modal.com/id/ap-dnHfMFNftk6lgyIHf07lDI).
- Coordinator: `fc-01M8T62RJDEACA20KJCXN2QA1W`.
- Exact submitted source SHA-256:
  `310c933bdb7104b0154f440a60bb38b5cdbbe1f478cfaaadcdf85bf4a1d81fff`.
- Local receipt:
  `results/arm_studies/lognormal-arms-v2-10ep-capcrps/launch.json`.

Startup logs confirm ordinary `loss=lognormal`, CUDA/bf16,
`evaluation_policy=cap_aware`, 160,000/4,000/20,000 train/validation/test rows,
5,000 steps per epoch and 50,000 total steps. The submitted uncommitted source
and request are preserved on the Volume; this branch's later documentation
edits do not alter that source snapshot.

The user narrowed the initially proposed regular-versus-censored comparison to
**one existing log-normal model, three seeds, capped CRPS**. Keep the previously
confirmed all-arm scope and A10 hardware: 1x/4x/20x, seeds 0/1/2, nine runs total,
ten epochs per run, with every completed epoch retained. Do not implement or launch
a censored likelihood, a truncated distribution, or a second/capped model.

Training is unchanged: ordinary uncensored log-normal token-density NLL, treating
2,048-token observations as exact and including the log-length Jacobian. Raw
parameters, means, ranking scores and exported quantiles remain unbounded. The
initial ignore-cap decision still describes this likelihood and the completed v1
study; it does **not** describe v2's checkpoint-selection/evaluation metric.

Set `--lognormal_eval_policy cap_aware` for validation selection and final
validation/test evaluation. CRPS integrates the ordinary log-normal CDF over
[1, 2048], using the same target-indicator convention as the 64-bin benchmark:
explicit censor flags or lengths at/above the cap contribute a zero indicator
throughout the integration interval. This ignores forecast error above the cap;
it does not modify the predictive likelihood. Numerical integration uses 2,048
log-spaced grid points plus the original 64-bin boundaries and splits the
observation's grid cell exactly. Coverage follows the existing cap-aware
convention; pinball/tail diagnostics use capped service-length quantiles.
NLL remains the exact-observation density score and is labeled separately.
Full-support v1 scoring remains the default and cannot be mixed with cap-aware
scores. Cap-aware evaluation rejects a cap different from the saved run's cap.

The separate request is `experiments/lognormal_arms_v2_launch.json`, study
`lognormal-arms-v2-10ep-capcrps`, on `lenrank-qwen-data/qwen_arms_v2`.
Its three training-file SHA-256 values are pinned to v2; shared validation and
test hashes remain identical to v1. Each arm has 160,000 training responses:
160,000/40,000/8,000 prompts respectively, with 1/4/20 responses per prompt.
Validation has 4,000 rows and test has 20,000. Encoder revision, batch size,
optimizer, learning rate, dropout, pooling and split identities retain the
existing study setup. `reference_pr` refers to PR #1's setup/launcher conventions,
not to v2 data provenance; the request's dataset name and fingerprints identify
the actual inputs. A10 is configured explicitly via Modal worker options,
with a four-hour worker timeout; the old v1 request still defaults to T4.

The pre-submission estimate is roughly 2-2.5 hours per A10 run, or 2-3 hours
wall-clock if all nine GPUs are available concurrently, excluding queue delays.
This scales the measured 160,000-row A10 baseline's 61.5-minute five-epoch
training time to ten epochs; it is an estimate, not a completed v2 measurement.
The earlier 4-6-hour estimate was for two models/18 runs and no longer applies.

Launch manually, only after offline checks and fingerprint preflight:

```bash
python -m scripts.modal_lognormal_study --request experiments/lognormal_arms_v2_launch.json --launch
```

Persist the launch receipt in
`results/arm_studies/lognormal-arms-v2-10ep-capcrps/launch.json`, and source,
request, status, per-run artifacts and analysis under the corresponding new
Volume namespace. The historical automatic launch request/workflow and v1
outputs are unchanged. Compare completed results against 83.7220 validation
CRPS for v2 64-bin 1x; report both the mean of per-seed selected epochs and the
best common-epoch three-seed mean. Do not claim improvement until these results
exist. Ten versus five training epochs and the different head/likelihood remain
intentional differences, even with a matched data budget and GPU family.

## Consolidation when the branches merge

The other session's existing results document is `experiments/ablation-log.md`,
on branch `itshannonk-project-state-review`; it is not present on this branch yet.
Its top-level sections are "Gaussian response-length predictor" and
"Recording future ablations".

When both branches are integrated, merge the substantive contents of this file into
that document under a parallel "Response-length distribution family selection"
section. Preserve the existing Gaussian experiment history and its
`experiments/figures/gaussian-20ep-validation-loss.png` reference, distinguish this
decision from those experiments, and retain the distinction between completed
descriptive results and the unexecuted comparison protocol. Include the separate neural
objective experiment and its actual execution status. Update inbound links and
remove this standalone file only after consolidation. The documents have not yet
been consolidated, and this note does not request merging either branch now.
