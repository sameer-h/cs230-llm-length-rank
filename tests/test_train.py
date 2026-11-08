"""End-to-end tests for lenrank.train, lenrank.baselines and lenrank.data.dataset (CPU, tiny encoder)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import kendalltau

from lenrank import baselines, train
from lenrank.data.dataset import EpochBatchSampler, PadCollator, PromptDataset, format_inputs, subsample_positions
from lenrank.testing_utils import build_tiny_encoder, make_fake_processed

PRED_COLUMNS = ["conversation_id", "model", "prompt_len", "resp_len", "score"]
N_TRAIN, N_VAL, N_TEST = 1200, 300, 300
META_KEYS = {"method", "loss", "models", "args", "train_time_s", "device",
             "train_examples_per_s", "infer_examples_per_s", "infer_ms_per_request_bs1"}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("lenrank")
    enc = build_tiny_encoder(root / "enc")
    data = root / "data"
    data.mkdir()
    df = make_fake_processed(N_TRAIN + N_VAL + N_TEST, seed=0)
    df.iloc[:N_TRAIN].reset_index(drop=True).to_parquet(data / "train.parquet", index=False)
    df.iloc[N_TRAIN:N_TRAIN + N_VAL].reset_index(drop=True).to_parquet(data / "val.parquet", index=False)
    df.iloc[N_TRAIN + N_VAL:].reset_index(drop=True).to_parquet(data / "test.parquet", index=False)
    return {"enc": str(enc), "data": str(data), "out": str(root / "preds")}


def run_train(env, loss, run_name, *extra):
    argv = ["--data_dir", env["data"], "--encoder", env["enc"], "--loss", loss, "--run_name", run_name,
            "--out_dir", env["out"], "--no_progress", "--bench_bs1", "20", "--log_every", "10", *extra]
    return train.main(argv)


def check_pred_file(path, split_df):
    pred = pd.read_parquet(path)
    assert list(pred.columns) == PRED_COLUMNS
    assert pred["score"].dtype == np.float64 and np.isfinite(pred["score"]).all()
    assert len(pred) == len(split_df)
    assert pred["conversation_id"].tolist() == split_df["conversation_id"].tolist()
    np.testing.assert_array_equal(pred["resp_len"].to_numpy(), split_df["resp_len"].to_numpy())
    return pred


# ----------------------------------------------------------------------------- train.py


@pytest.mark.parametrize("loss", train.LOSSES)
def test_train_end_to_end_writes_schema(env, loss):
    res = run_train(env, loss, f"e2e_{loss}", "--lr", "1e-3", "--max_steps", "30", "--eval_every_steps", "15",
                    "--max_eval", "50")
    run_dir = res["run_dir"]
    val_df = pd.read_parquet(f"{env['data']}/val.parquet")
    test_df = pd.read_parquet(f"{env['data']}/test.parquet")
    check_pred_file(f"{run_dir}/val.parquet", val_df)  # full val, not the monitoring subset
    check_pred_file(f"{run_dir}/test.parquet", test_df)

    log = pd.read_csv(f"{run_dir}/train_log.csv")
    assert list(log.columns) == ["step", "epoch", "loss", "lr", "elapsed_s"]
    assert log["step"].iloc[-1] == 30 and np.isfinite(log["loss"]).all()
    hist = pd.read_csv(f"{run_dir}/val_history.csv")
    assert list(hist.columns) == ["step", "kendall_tau_b", "weighted_pairwise_acc"]
    assert hist["step"].tolist() == [15, 30]

    meta = json.load(open(f"{run_dir}/meta.json"))
    assert META_KEYS <= set(meta)
    assert meta["loss"] == loss and meta["models"] == ["model-a", "model-b"] and meta["device"] == "cpu"
    assert meta["n_val"] == N_VAL and meta["n_test"] == N_TEST and meta["n_val_monitor"] == 100
    assert meta["train_examples_per_s"] > 0 and meta["infer_examples_per_s"] > 0
    assert meta["infer_ms_per_request_bs1"] > 0
    assert meta["batch_by_model"] == (loss in train.RANKING_LOSSES)
    if loss == "bucket":
        edges = meta["bucket_edges"]
        assert len(edges) >= 2 and meta["n_outputs"] == len(edges) + 1
        assert pd.read_parquet(f"{run_dir}/test.parquet")["score"].between(0, len(edges)).all()


def test_trained_ranker_beats_random_on_heldout(env):
    res = run_train(env, "pairwise_weighted", "learn_pw", "--lr", "1e-3", "--epochs", "3", "--condition_on_model")
    pred = pd.read_parquet(f"{res['run_dir']}/test.parquet")
    for m, d in pred.groupby("model"):
        tau = kendalltau(d["resp_len"], d["score"]).statistic
        assert tau > 0.3, (m, tau)
    assert res["meta"]["test_metrics"]["weighted_pairwise_acc"] > 0.75


def test_training_is_reproducible(env):
    a = run_train(env, "listmle", "repro_a", "--max_steps", "5", "--seed", "3")
    b = run_train(env, "listmle", "repro_b", "--max_steps", "5", "--seed", "3")
    sa = pd.read_parquet(f"{a['run_dir']}/test.parquet")["score"].to_numpy()
    sb = pd.read_parquet(f"{b['run_dir']}/test.parquet")["score"].to_numpy()
    np.testing.assert_allclose(sa, sb, rtol=1e-5, atol=1e-6)


def test_single_model_run_and_train_cap(env):
    res = run_train(env, "mse_log", "single", "--models", "model-b", "--max_train", "100", "--max_steps", "3")
    meta = res["meta"]
    assert meta["models"] == ["model-b"] and meta["n_train"] == 100
    assert set(pd.read_parquet(f"{res['run_dir']}/test.parquet")["model"]) == {"model-b"}


def test_weighted_pairwise_accuracy_matches_bruteforce():
    rng = np.random.default_rng(0)
    for n in [2, 3, 5, 8, 17, 64, 131]:
        L = rng.integers(1, 20, size=n).astype(float)  # ties in lengths
        s = rng.integers(0, 6, size=n).astype(float)  # ties in scores
        fast = train._weighted_pairwise_accuracy(L, s)
        slow = train._weighted_pairwise_accuracy_bruteforce(L, s)
        assert fast == pytest.approx(slow, rel=1e-12), n
    L = rng.lognormal(5, 1, size=500)
    assert train._weighted_pairwise_accuracy(L, L) == pytest.approx(1.0)
    assert train._weighted_pairwise_accuracy(L, -L) == pytest.approx(0.0)
    assert train._weighted_pairwise_accuracy(L, np.zeros_like(L)) == pytest.approx(0.5)


def test_device_and_precision_resolution_on_cpu():
    if not torch.cuda.is_available() and not torch.backends.mps.is_available():
        assert train.resolve_device("auto").type == "cpu"
    assert train.resolve_amp_dtype(torch.device("cpu"), "auto") is None
    assert train.resolve_amp_dtype(torch.device("cpu"), "bf16") is None


# ----------------------------------------------------------------------------- dataset


def test_dataset_dynamic_padding_truncation_and_conditioning(env):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(env["enc"])
    df = make_fake_processed(40, seed=1)
    df.loc[0, "prompt"] = " ".join(["essay"] * 50)
    ds = PromptDataset(df, tok, max_len=16, condition_on_model=True, model_to_id={"model-a": 0, "model-b": 1})
    assert ds.n_tokens.max() == 16  # truncated, including [CLS] and [SEP]
    assert format_inputs(df.iloc[:1], True)[0].startswith(f"[{df.loc[0, 'model']}] ")
    item = ds[1]
    assert item["input_ids"][1] == tok.convert_tokens_to_ids(f"[{df.loc[1, 'model']}]")

    batch = PadCollator(tok.pad_token_id)([ds[i] for i in (1, 2, 3)])
    width = int(ds.n_tokens[[1, 2, 3]].max())
    assert batch["input_ids"].shape == (3, width)
    np.testing.assert_array_equal(batch["attention_mask"].sum(1).numpy(), ds.n_tokens[[1, 2, 3]])
    assert batch["resp_len"].dtype == torch.float32 and batch["group"].dtype == torch.int64
    assert batch["index"].tolist() == [1, 2, 3]
    assert PadCollator(tok.pad_token_id, pad_to_multiple_of=8)([ds[1]])["input_ids"].shape[1] % 8 == 0

    sub = ds.subset(np.array([5, 7]))
    assert len(sub) == 2 and sub[1]["index"] == 7
    np.testing.assert_array_equal(sub[0]["input_ids"], ds[5]["input_ids"])


def test_batch_by_model_sampler():
    groups = np.array([0] * 70 + [1] * 45 + [2] * 1)
    s = EpochBatchSampler(groups, batch_size=16, by_group=True, seed=0, min_batch=2)
    batches = list(s)
    assert len(batches) == len(s) == 5 + 3  # 70 -> 4 full + 6, 45 -> 2 full + 13, singleton dropped
    for b in batches:
        assert len(set(groups[b])) == 1 and len(b) >= 2
    assert sorted(i for b in batches for i in b) == list(range(115))
    s.set_epoch(1)
    assert [list(b) for b in s] != batches  # reshuffled each epoch
    s.set_epoch(0)
    assert [list(b) for b in s] == batches  # reproducible
    mixed = EpochBatchSampler(groups, batch_size=16, by_group=False, seed=0)
    assert len(list(mixed)) == len(mixed) == 8 and any(len(set(groups[b])) > 1 for b in mixed)


def test_subsample_positions_per_model_and_deterministic():
    models = np.array(["a"] * 50 + ["b"] * 10)
    pos = subsample_positions(models, 20, seed=0)
    assert (models[pos] == "a").sum() == 20 and (models[pos] == "b").sum() == 10
    np.testing.assert_array_equal(pos, subsample_positions(models, 20, seed=0))
    assert np.all(np.diff(pos) > 0)
    np.testing.assert_array_equal(subsample_positions(models, None), np.arange(60))


# ----------------------------------------------------------------------------- baselines


def test_baselines_write_outputs_and_oracle_is_perfect(env):
    out = env["out"] + "_baselines"
    res = baselines.main(["--data_dir", env["data"], "--out_dir", out])
    val_df = pd.read_parquet(f"{env['data']}/val.parquet")
    test_df = pd.read_parquet(f"{env['data']}/test.parquet")
    for method in baselines.METHODS:
        check_pred_file(f"{out}/{method}/val.parquet", val_df)
        pred = check_pred_file(f"{out}/{method}/test.parquet", test_df)
        meta = json.load(open(f"{out}/{method}/meta.json"))
        assert {"method", "loss", "models", "args", "train_time_s", "device"} <= set(meta)
        assert meta["method"] == method
        taus = [kendalltau(d["resp_len"], d["score"]).statistic for _, d in pred.groupby("model")]
        if method == "oracle":
            assert all(t == pytest.approx(1.0) for t in taus)
        if method == "random":
            assert all(abs(t) < 0.15 for t in taus)
        if method == "tfidf_ridge":
            assert all(t > 0.3 for t in taus)
    assert res["oracle"]["test_metrics"]["weighted_pairwise_acc"] == pytest.approx(1.0)


def test_baselines_train_cap_matches_train_py_subset(env):
    out = env["out"] + "_baselines_cap"
    res = baselines.main(["--data_dir", env["data"], "--out_dir", out, "--methods", "prompt_len_lr",
                          "--max_train", "100", "--name_suffix", "_cap100"])
    assert res["prompt_len_lr"]["n_train_per_model"] == {"model-a": 100, "model-b": 100}
    assert (pd.read_parquet(f"{out}/prompt_len_lr_cap100/test.parquet")["score"].notna()).all()
