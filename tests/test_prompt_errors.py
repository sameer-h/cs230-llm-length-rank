import json

import numpy as np
import pandas as pd
import pytest

from lenrank import dist as D
from scripts.analyze_prompt_errors import analyze, main


def inputs(tmp_path):
    source = pd.DataFrame({
        "conversation_id": ["a0", "a1", "b0"],
        "prompt_hash": ["a", "a", "b"],
        "prompt": ["Long | request\nwith `code`", "Long | request\nwith `code`", "Short request"],
        "resp_len": [10, 5, 2],
        "censored": [False, True, False],
    })
    data = tmp_path / "val.parquet"
    source.to_parquet(data, index=False)
    for seed, probs in enumerate(([1., 0., 0.], [0.8, 0.2, 0.])):
        run = tmp_path / f"dist-1x-s{seed}"
        run.mkdir()
        shuffled = source.iloc[[2, 0, 1]]
        shuffled.drop(columns="prompt").to_parquet(run / "val.parquet", index=False)
        np.save(run / "val_probs.npy", np.tile(probs, (3, 1)))
        (run / "meta.json").write_text(json.dumps({"cap": 10, "dist_edges": D.make_log_bins(10, 3).tolist()}))
    return data, ["dist-1x-s0", "dist-1x-s1"]


def test_ranking_and_prompt_weighted_censoring_summary(tmp_path):
    data, runs = inputs(tmp_path)
    ranking, summary = analyze(tmp_path, runs, data, cap=10, top_n=1)
    assert ranking["prompt_hash"].tolist() == ["a", "b"]
    assert ranking.iloc[0]["observed_mean"] == 10  # explicit censoring below cap also counts
    assert ranking.iloc[0]["cap_hits"] == 2  # unflagged response at cap also counts
    assert ranking.iloc[0]["crps_seed_sd"] > 0
    all_rows = summary.set_index("group").loc["all"]
    assert all_rows["average_observed_response_length"] == 6  # prompt weighted, not 22/3
    assert all_rows["prompts_with_cap_hit"] == 1
    assert all_rows["share_prompts_with_cap_hit"] == 0.5
    assert summary.set_index("group").loc["top_1", "share_total_crps"] > 0.5


def test_label_mismatch_rejected(tmp_path):
    data, runs = inputs(tmp_path)
    path = tmp_path / runs[0] / "val.parquet"
    wrong = pd.read_parquet(path)
    wrong.loc[0, "resp_len"] = 3
    wrong.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="resp_len differs"):
        analyze(tmp_path, runs, data, cap=10)


def test_cli_outputs_and_escaped_prompt(tmp_path):
    data, runs = inputs(tmp_path)
    out = tmp_path / "analysis"
    main(["--preds_dir", str(tmp_path), "--runs", *runs, "--data_path", str(data),
          "--cap", "10", "--top_n", "1", "--out_dir", str(out)])
    assert len(pd.read_csv(out / "prompt_ranking.csv")) == 2
    assert len(pd.read_csv(out / "summary.csv")) == 3
    text = (out / "top_prompts.md").read_text()
    assert "Long &#124; request<br>with &#96;code&#96;" in text
    assert "| 2 |" not in text
