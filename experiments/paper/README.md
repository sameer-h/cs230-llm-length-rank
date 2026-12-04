# Requests behind the paper

Each JSON file here is the exact request that launched one study in the report, recovered from
the history of the launch files. Results land on the Modal Volume `lenrank-qwen-data` under the
study name. Launch one with its script, for example:

```bash
python -m scripts.modal_arms_study --request experiments/paper/arms-v2.json
```

| Request | Launcher | Produces |
| --- | --- | --- |
| `scale-up.json` | `scripts.modal_scale_up` | 160,000-generation training sets (`qwen_arms_v2`) and the recompute cost measurement |
| `arms-v1.json`, `arms-v1-tie.json` | `scripts.modal_arms_study` | 64-bin, Gaussian, L1 and TIE predictors at the 40,000 budget |
| `arms-v2.json`, `arms-v2-tie.json` | `scripts.modal_arms_study` | the same predictors at the 160,000 budget |
| `ltr-v1.json`, `ltr-v2.json` | `scripts.modal_arms_study` | ListMLE rankers for the LTR scheduling baseline |
| `arms-v1-analyze.json`, `arms-v2-analyze.json` | `scripts.modal_arms_study` | metrics and paired bootstrap intervals for each budget, TIE included |
| `drop-v2-d00.json`, `drop-v2-d02.json`, `drop-v2-d03.json`, `drop-v2-h05.json` | `scripts.modal_arms_study` | dropout study on the 64-bin head (the default run, dropout 0.1, is `arms-v2`) |
| `sched-v1-cost.json` | `scripts.modal_sched_study` | scheduling with the 40,000-budget predictors |
| `sched-v2.json` | `scripts.modal_sched_study` | main scheduling study, all recompute costs, one and eight slots |
| `sched-v2-lognormal.json` | `scripts.modal_sched_study` | the same grid at c = 0.015 with the log-normal head added |

The log-normal and censored-head studies have their own requests one level up:
`lognormal_arms_launch.json`, `lognormal_arms_v2_launch.json`, `cap_train.json` and `cap_sched.json`.

`wait_hours` and `wait_for` only delay a job until its inputs exist; they do not change results.
