"""End-to-end tests for lenrank.train, lenrank.baselines and lenrank.data.dataset (CPU, tiny encoder)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import kendalltau

from lenrank import baselines, train
from lenrank import dist as D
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
            "--out_dir", env["out"], "--no_progress", "--bench_bs1", "20", "--log_every", "10",
            "--device", "cpu", *extra]  # CPU keeps tests deterministic on Macs with MPS and on GPU hosts
    return train.main(argv)


def expected_columns(loss=None):
    """Base schema; distribution and point heads append their extra columns."""
    if loss == "gaussian":
        return PRED_COLUMNS + ["prompt_hash", "censored", "pred_mean", "pred_sigma", "pred_capped_mean",
                               *D.DEFAULT_QUANTILES]
    if loss == "dist":
        return PRED_COLUMNS + ["prompt_hash", "censored"] + train.DIST_PRED_COLUMNS
    if loss == "tie":
        return PRED_COLUMNS + ["prompt_hash", "censored", "pred_logt_mu", "pred_logt_sigma", "pred_mean",
                               *D.DEFAULT_QUANTILES]
    if loss in train.POINT_LOSSES:
        return PRED_COLUMNS + ["prompt_hash", "censored", "pred_len"]
    return PRED_COLUMNS


def check_pred_file(path, split_df, loss=None):
    pred = pd.read_parquet(path)
    assert list(pred.columns) == expected_columns(loss)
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
    if loss != "gaussian":
        assert not (Path(run_dir) / "epochs").exists()
    val_df = pd.read_parquet(f"{env['data']}/val.parquet")
    test_df = pd.read_parquet(f"{env['data']}/test.parquet")
    check_pred_file(f"{run_dir}/val.parquet", val_df, loss)  # full val, not the monitoring subset
    pred = check_pred_file(f"{run_dir}/test.parquet", test_df, loss)

    log = pd.read_csv(f"{run_dir}/train_log.csv")
    assert list(log.columns) == ["step", "epoch", "loss", "lr", "elapsed_s"]
    assert log["step"].iloc[-1] == 30 and np.isfinite(log["loss"]).all()
    hist = pd.read_csv(f"{run_dir}/val_history.csv")
    assert list(hist.columns) == train.val_history_columns(loss)
    assert hist.columns[:3].tolist() == ["step", "kendall_tau_b", "weighted_pairwise_acc"]
    assert hist["step"].tolist() == [15, 30] and np.isfinite(hist.iloc[:, 1:].to_numpy()).all()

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
    if loss == "dist":
        assert meta["n_outputs"] == 64 and meta["cap"] == 2048
        probs = np.load(f"{run_dir}/test_probs.npy")
        assert probs.shape == (N_TEST, 64)
        np.testing.assert_allclose(pred["score"], D.mean_length(probs, meta["dist_edges"]), rtol=1e-5)
    if loss == "mse_log":
        expected = np.expm1(pred["score"] * meta["target_log1p_std"] + meta["target_log1p_mean"])
        np.testing.assert_allclose(pred["pred_len"], expected, rtol=1e-10)
    if loss in train.POINT_LOSSES or loss in ("dist", "gaussian", "tie"):
        assert set(meta["test_dist_metrics"]) >= {"crps"} and meta["test_dist_metrics"]["crps"] > 0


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


def test_head_bias_prior_initialization(env):
    from lenrank.models.encoder import LengthRanker

    y = np.array([3.0, 40.0, 40.0, 41.0, 900.0, 5000.0, 2048.0, 120.0])
    cens = D.censored_flags(y, 2048)
    edges = D.make_log_bins(2048, 64)
    model = LengthRanker(env["enc"], n_outputs=64)
    train.init_head_bias(model, "dist", y, cens, edges, 1.0, 2048)
    prior = torch.softmax(model.head.bias.detach(), dim=0).numpy()
    counts = np.bincount(D.bin_index(np.minimum(y, 2048), edges), minlength=64)
    np.testing.assert_allclose(prior, (counts + 1) / (counts.sum() + 64), rtol=1e-5)
    assert prior.argmax() == D.bin_index([40.0], edges)[0]  # 40, 40, 41 share the most frequent bin
    assert prior[-1] == np.sort(prior)[-2]  # two censored rows -> overflow is the next most likely
    scalar = LengthRanker(env["enc"], n_outputs=1)
    train.init_head_bias(scalar, "l1", y, cens, None, 100.0, 2048)
    assert scalar.head.bias.item() == pytest.approx(np.median(np.minimum(y, 2048)) / 100.0)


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


# ----------------------------------------------------------------------------- epoch selection


@pytest.mark.parametrize("loss", ["dist", "gaussian", "l1"])
def test_select_best_writes_predictions_from_the_best_validation_epoch(env, loss):
    res = run_train(env, loss, f"best_{loss}", "--lr", "3e-3", "--epochs", "4", "--select_best", "val_crps",
                    "--save_model")
    run_dir, meta = res["run_dir"], res["meta"]
    hist = pd.read_csv(f"{run_dir}/val_history.csv")
    steps = meta["steps_per_epoch"]
    assert hist["step"].tolist() == [steps * (k + 1) for k in range(4)]  # one row per epoch, none added at the end
    sel = meta["selection"]
    best = int(hist["val_crps"].to_numpy().argmin())
    assert sel["criterion"] == "val_crps" and sel["selected_epoch"] == best + 1 and sel["selected_step"] == steps * (best + 1)
    assert sel["val_crps"] == pytest.approx(hist["val_crps"].iloc[best]) and sel["epochs_run"] == 4
    # The reported validation metrics and the saved weights are those of the selected epoch.
    assert meta["val_dist_metrics"]["crps"] == pytest.approx(sel["val_crps"], rel=1e-6)
    state = torch.load(f"{run_dir}/model.pt", weights_only=True)["state_dict"]
    assert all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point())
    if loss == "gaussian":  # the final model is the selected epoch's snapshot
        snap = torch.load(f"{run_dir}/epochs/epoch-{best + 1:04d}/model.pt", weights_only=True)["state_dict"]
        assert all(torch.equal(state[k], snap[k]) for k in state)


def test_select_best_differs_from_the_last_epoch_when_validation_gets_worse(env):
    # A large learning rate on a tiny training set overfits within a few epochs.
    common = ("--lr", "1e-2", "--epochs", "6", "--max_train", "40", "--batch_size", "8", "--seed", "1")
    last = run_train(env, "gaussian", "sel_last", *common, "--eval_every_epoch")
    best = run_train(env, "gaussian", "sel_best", *common, "--select_best", "val_crps")
    hist = pd.read_csv(f"{best['run_dir']}/val_history.csv")
    pd.testing.assert_frame_equal(hist, pd.read_csv(f"{last['run_dir']}/val_history.csv"))  # same training trajectory
    assert last["meta"]["selection"] is None
    assert best["meta"]["val_dist_metrics"]["crps"] == pytest.approx(hist["val_crps"].min(), rel=1e-6)
    assert last["meta"]["val_dist_metrics"]["crps"] == pytest.approx(hist["val_crps"].iloc[-1], rel=1e-6)
    if hist["val_crps"].idxmin() != len(hist) - 1:
        a = pd.read_parquet(f"{best['run_dir']}/test.parquet")["score"]
        b = pd.read_parquet(f"{last['run_dir']}/test.parquet")["score"]
        assert not np.allclose(a, b)


def test_patience_stops_early_and_keeps_the_best_epoch(env):
    res = run_train(env, "gaussian", "patience", "--lr", "1e-2", "--epochs", "12", "--max_train", "40",
                    "--batch_size", "8", "--seed", "1", "--select_best", "val_crps", "--patience", "2")
    hist = pd.read_csv(f"{res['run_dir']}/val_history.csv")
    sel = res["meta"]["selection"]
    best = int(hist["val_crps"].to_numpy().argmin())
    assert sel["selected_epoch"] == best + 1
    if len(hist) < 12:  # stopped early: exactly `patience` epochs after the best one
        assert res["meta"]["stopped_early"] and len(hist) == best + 1 + 2 and sel["epochs_run"] == len(hist)


def test_select_best_rejects_heads_without_validation_crps(env):
    with pytest.raises(SystemExit, match="val_crps"):
        run_train(env, "listmle", "sel_bad", "--select_best", "val_crps")
    with pytest.raises(SystemExit, match="patience"):
        run_train(env, "dist", "sel_bad2", "--patience", "2")


def test_select_best_by_validation_tau_for_a_ranking_head(env):
    res = run_train(env, "listmle", "best_tau", "--lr", "3e-3", "--epochs", "4", "--select_best", "val_tau")
    hist = pd.read_csv(f"{res['run_dir']}/val_history.csv")
    sel = res["meta"]["selection"]
    best = int(hist["kendall_tau_b"].to_numpy().argmax())
    assert len(hist) == 4 and sel["criterion"] == "val_tau" and sel["selected_epoch"] == best + 1
    assert sel["val_tau"] == pytest.approx(hist["kendall_tau_b"].iloc[best]) and sel["val_crps"] is None
    assert res["meta"]["val_metrics"]["kendall_tau_b"] == pytest.approx(sel["val_tau"], abs=1e-9)


def test_encoder_dropout_reaches_every_dropout_inside_the_encoder(env):
    from lenrank.models.encoder import LengthRanker

    def rates(model):
        return {m.p for m in model.encoder.modules() if isinstance(m, torch.nn.Dropout)}

    plain = LengthRanker(env["enc"], n_outputs=64, dropout=0.4)
    assert plain.dropout.p == 0.4 and rates(plain) and 0.3 not in rates(plain)  # the head's rate leaves the encoder alone
    model = LengthRanker(env["enc"], n_outputs=64, dropout=0.4, encoder_dropout=0.3)
    assert rates(model) == {0.3} and model.dropout.p == 0.4
    assert model.encoder.config.dropout == 0.3 and model.encoder.config.attention_dropout == 0.3
    with pytest.raises(ValueError, match="encoder_dropout"):
        LengthRanker(env["enc"], n_outputs=64, encoder_dropout=1.0)
    args = train.parse_args(["--loss", "dist", "--encoder_dropout", "0.2"])
    assert args.encoder_dropout == 0.2 and train.parse_args(["--loss", "dist"]).encoder_dropout is None
