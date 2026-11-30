"""Tests for lenrank.gen: generation stages, resume, vLLM adapter, arms and analysis (CPU only).

A tiny random Qwen2ForCausalLM with a byte-level BPE tokenizer and a Qwen-style chat template
stands in for Qwen2.5-1.5B-Instruct. The word-level tokenizer of lenrank.testing_utils does
not work here: transformers 5.x loads any directory whose config says model_type "qwen2" with
Qwen2Tokenizer, which rebuilds a byte-level BPE from the vocabulary. The vLLM backend is
exercised through a stand-in `vllm` module that records its calls.
"""
from __future__ import annotations

import json
import shutil
import sys
import types

import numpy as np
import pandas as pd
import pytest

from lenrank import gen as G
from lenrank.gen import analyze_gen, generate, make_arms
from lenrank.testing_utils import VOCAB_WORDS, make_fake_processed

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
CHAT_TEMPLATE = (
    "{%- if messages[0]['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}"
    "{%- for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
MAX_TOKENS = 8
SCALE = 0.01  # test 10 prompts, train_l1 400, train_l4 100, train_l20 20, val 10
CHUNK_GENS = 64
ROW_COLUMNS = ["prompt_hash", "split", "stage", "rank", "sample_idx", "prompt_len_qwen", "input_len",
               "resp_len", "finish_reason", "censored", "response"]


def build_tiny_qwen(save_dir, seed: int = 0, eos_weight: float = 0.05) -> str:
    """Save a tiny random Qwen2ForCausalLM plus tokenizer (chat template included) to save_dir.

    Every token embedding gets a constant first coordinate and only the end-of-turn row of the
    output layer reads it, so the model stops on its own with a moderate, version-independent
    probability per step (about half of 8-token generations stop early).
    """
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import GenerationConfig, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=320, special_tokens=SPECIALS, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    bpe.train_from_iterator([" ".join(VOCAB_WORDS)] * 4 + ["system user assistant You are a helpful assistant."], trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                  model_max_length=4096)
    tok.chat_template = CHAT_TEMPLATE
    tok.save_pretrained(save_dir)
    stop = [tok.eos_token_id, tok.pad_token_id]
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      eos_token_id=stop, pad_token_id=tok.pad_token_id, tie_word_embeddings=False)
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(cfg)
    with torch.no_grad():
        model.model.embed_tokens.weight[:, 0] = 5.0
        model.lm_head.weight[:, 0] = 0.0
        model.lm_head.weight[tok.eos_token_id, 0] = eos_weight
    # Qwen2.5-Instruct style defaults, read by both backends.
    model.generation_config = GenerationConfig(do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                               repetition_penalty=1.05, eos_token_id=stop, pad_token_id=tok.pad_token_id)
    model.save_pretrained(save_dir)
    return str(save_dir)


def write_fake_processed(data_dir) -> dict[str, pd.DataFrame]:
    """Processed splits with repeated prompts (same prompt_hash under another model, as in LMSYS)."""
    df = make_fake_processed(1100, seed=3)
    df["split"] = np.where(np.arange(len(df)) < 800, "train", np.where(np.arange(len(df)) < 950, "val", "test"))
    dup = df.iloc[np.r_[0:150, 950:980]].copy()
    dup["model"] = "model-c"
    dup["conversation_id"] = "a" + dup["conversation_id"]  # sorts first: becomes the representative
    dup["prompt"] = dup["prompt"].str.upper()
    full = pd.concat([df, dup], ignore_index=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split in ("train", "val", "test"):
        part = full[full["split"] == split].drop(columns="split").reset_index(drop=True)
        part.to_parquet(data_dir / f"{split}.parquet", index=False)
        splits[split] = part
    return splits


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    from transformers import AutoTokenizer

    root = tmp_path_factory.mktemp("gen")
    model = build_tiny_qwen(root / "qwen")
    data = root / "processed"
    splits = write_fake_processed(data)
    tok = AutoTokenizer.from_pretrained(model)
    _, input_len, _ = generate.encode_prompts(tok, pd.concat(splits.values())["prompt"].tolist())
    max_prompt = int(np.percentile(input_len, 85))  # about 15% of prompts are too long
    base = ["--data_dir", str(data), "--model", model, "--backend", "hf", "--device", "cpu",
            "--max_tokens", str(MAX_TOKENS), "--max_prompt_tokens", str(max_prompt),
            "--max_model_len", str(max_prompt + MAX_TOKENS), "--chunk_gens", str(CHUNK_GENS),
            "--size_scale", str(SCALE), "--hf_batch_size", "64", "--seed", "0"]
    out = root / "qwen_gen"
    summary = generate.main([*base, "--out_dir", str(out), "--stage", "all"])
    return {"root": root, "model": model, "data": data, "splits": splits, "tok": tok, "base": base,
            "out": out, "summary": summary, "max_prompt": max_prompt}


def run_gen(env, out, *extra):
    return generate.main([*env["base"], "--out_dir", str(out), *extra])


def targets():
    return {s: G.stage_target(G.STAGES[s], SCALE) for s in G.STAGE_ORDER}


# ----------------------------------------------------------------------------- unit tests


def test_trim_generated_finds_first_stop_token():
    gen = np.array([[5, 6, 2, 0, 0], [5, 6, 7, 8, 9], [2, 0, 0, 0, 0], [5, 0, 0, 0, 0]])
    length, stopped = generate.trim_generated(gen, [0, 2])
    np.testing.assert_array_equal(length, [3, 5, 1, 2])
    np.testing.assert_array_equal(stopped, [True, False, True, True])


def test_request_seeds_depend_on_stage_and_prompt_only():
    a = generate.request_seeds(0, "train_l1", ["h1", "h2", "h3"])
    np.testing.assert_array_equal(a, generate.request_seeds(0, "train_l1", ["h1", "h2", "h3"]))
    np.testing.assert_array_equal(a[1:], generate.request_seeds(0, "train_l1", ["h2", "h3"]))  # chunking-free
    assert not np.any(a == generate.request_seeds(0, "train_l4", ["h1", "h2", "h3"]))
    assert not np.any(a == generate.request_seeds(1, "train_l1", ["h1", "h2", "h3"]))
    assert len(set(a.tolist())) == 3 and a.min() >= 0 and a.max() + 20 < 2**31


def test_design_budget():
    assert G.BUDGET_MAIN == 122_000 and G.BUDGET_VAL == 4_000
    for stage, k in G.ARMS.values():
        assert G.STAGES[stage].n_prompts * k == 40_000
    assert [G.stage_target(G.STAGES[s], SCALE) for s in G.STAGE_ORDER] == [10, 400, 100, 20, 10]


def test_unique_prompts_dedup_order_and_representative(env, tmp_path):
    data, train = env["data"], env["splits"]["train"]
    pool = G.unique_prompts(data, "train", seed=0)
    assert pool["prompt_hash"].is_unique and set(pool["prompt_hash"]) == set(train["prompt_hash"])
    pd.testing.assert_frame_equal(pool, G.unique_prompts(data, "train", seed=0))
    assert not pool["prompt_hash"].equals(G.unique_prompts(data, "train", seed=1)["prompt_hash"])
    # representative text = row with the smallest conversation_id (the upper-cased duplicate here)
    rep = train.sort_values("conversation_id").drop_duplicates("prompt_hash").set_index("prompt_hash")["prompt"]
    assert (pool.set_index("prompt_hash")["prompt"] == rep.reindex(pool["prompt_hash"])).all()
    # the order does not depend on the row order of the parquet file
    shuffled = tmp_path / "shuffled"
    shuffled.mkdir()
    train.sample(frac=1.0, random_state=5).to_parquet(shuffled / "train.parquet", index=False)
    pd.testing.assert_frame_equal(pool, G.unique_prompts(shuffled, "train", seed=0))


def test_variance_decomposition_and_ceiling_recover_known_icc():
    rng = np.random.default_rng(0)
    G_, n = 600, 20
    mu = rng.normal(size=G_)
    y = np.repeat(mu, n) + rng.normal(size=G_ * n)  # ICC = 0.5
    groups = np.repeat(np.arange(G_), n)
    vd = analyze_gen.variance_decomposition(y, groups)
    assert abs(vd["icc"] - 0.5) < 0.06 and abs(vd["var_within"] - 1.0) < 0.05
    keep = rng.random(G_ * n) > 0.2  # unbalanced groups
    assert abs(analyze_gen.variance_decomposition(y[keep], groups[keep])["icc"] - 0.5) < 0.07
    df = pd.DataFrame({"prompt_hash": groups, "sample_idx": np.tile(np.arange(n), G_), "resp_len": np.exp(3 + y)})
    c = analyze_gen.resampling_ceiling(df, n_boot=20)
    assert abs(c["tau_r0_r1"] - 2 / np.pi * np.arcsin(0.5)) < 0.06
    rho = 1.0 / np.sqrt((1 + 1 / 19) * 2)  # mean of 19 draws vs one draw
    assert c["tau_mean_rest_r0"] > c["tau_r0_r1"]
    assert abs(c["tau_mean_rest_r0"] - 2 / np.pi * np.arcsin(rho)) < 0.08
    assert c["tau_r0_r1_ci95"][0] < c["tau_r0_r1"] < c["tau_r0_r1_ci95"][1]


# ----------------------------------------------------------------------------- generate.py


def test_stage_sizes_schema_and_censoring(env):
    out, tg = env["out"], targets()
    all_rows = []
    for s in G.STAGE_ORDER:
        st = G.STAGES[s]
        df = G.read_stage(out, s)
        assert list(df.columns) == ROW_COLUMNS
        assert len(df) == tg[s] * st.n_samples
        assert (df["split"] == st.split).all() and (df["stage"] == s).all()
        for col in ("rank", "sample_idx", "prompt_len_qwen", "input_len", "resp_len"):
            assert df[col].dtype == np.int32, col
        assert df["censored"].dtype == bool
        assert set(df["rank"]) == set(range(tg[s]))
        per_rank = df.groupby("rank")["sample_idx"].apply(lambda x: tuple(sorted(x)))
        assert (per_rank == tuple(range(st.sample_start, st.sample_end))).all()
        assert df.groupby("rank")["prompt_hash"].nunique().eq(1).all()
        assert set(df["prompt_hash"]) <= set(env["splits"][st.split]["prompt_hash"])
        cfg = G.read_stage_config(out, s)
        assert cfg["n_prompts"] == tg[s] and cfg["design_n_prompts"] == st.n_prompts
        assert len(G.chunk_paths(out, s)) == cfg["n_chunks"] == -(-tg[s] // cfg["settings"]["chunk_prompts"])
        all_rows.append(df)
    df = pd.concat(all_rows)
    assert df["resp_len"].between(1, MAX_TOKENS).all()
    assert df["input_len"].le(env["max_prompt"]).all()
    assert set(df["finish_reason"]) == {"stop", "length"}
    np.testing.assert_array_equal(df["censored"], (df["finish_reason"] == "length") | (df["resp_len"] >= MAX_TOKENS))
    assert (df.loc[df["finish_reason"] == "length", "resp_len"] == MAX_TOKENS).all()
    assert 0.1 < df["censored"].mean() < 0.9
    # skipped long prompts are counted, and kept prompts are re-countable with the tokenizer
    meta = json.loads((out / "prompts_train.json").read_text())
    assert meta["n_dropped_too_long"] > 0 and meta["n_kept"] + meta["n_dropped_too_long"] == meta["n_scanned"]
    pool = G.unique_prompts(env["data"], "test", 0).set_index("prompt_hash")["prompt"]
    test = G.read_stage(out, "test").drop_duplicates("rank")
    _, input_len, prompt_len = generate.encode_prompts(env["tok"], pool.loc[test["prompt_hash"]].tolist())
    np.testing.assert_array_equal(input_len, test["input_len"])
    np.testing.assert_array_equal(prompt_len, test["prompt_len_qwen"])
    tp = pd.read_csv(out / "throughput.csv")
    assert len(tp) == sum(len(G.chunk_paths(out, s)) for s in G.STAGE_ORDER)
    assert {"stage", "chunk", "n_gen", "output_tokens", "seconds", "tokens_per_s", "gens_per_s"} <= set(tp.columns)
    assert tp["n_gen"].sum() == len(df) and tp["output_tokens"].sum() == df["resp_len"].sum()


def test_train_stages_are_nested(env):
    out, tg = env["out"], targets()
    l1, l4, l20 = (G.read_stage(out, s) for s in G.TRAIN_STAGES)
    by_rank = l1.set_index("rank")["prompt_hash"]
    for later, n in ((l4, tg["train_l4"]), (l20, tg["train_l20"])):
        assert later["rank"].max() == n - 1
        assert (later.set_index("rank")["prompt_hash"] == by_rank.reindex(later["rank"]).to_numpy()).all()
    train = pd.concat([l1, l4, l20])
    assert not train.duplicated(["prompt_hash", "sample_idx"]).any()
    samples = train.groupby("rank")["sample_idx"].apply(lambda x: tuple(sorted(x)))
    expect = np.where(samples.index < tg["train_l20"], 20, np.where(samples.index < tg["train_l4"], 4, 1))
    np.testing.assert_array_equal(samples.map(len).to_numpy(), expect)


def test_rerun_is_a_noop_and_lost_chunk_is_regenerated_identically(env, tmp_path):
    out = tmp_path / "copy"
    shutil.copytree(env["out"], out)
    n_tp = len(pd.read_csv(out / "throughput.csv"))
    mtimes = {p: p.stat().st_mtime_ns for s in G.STAGE_ORDER for p in G.chunk_paths(out, s)}
    summary = run_gen(env, out, "--stage", "all")
    assert summary["nothing_to_do"] and summary["backend"] is None  # no tokenizer or model loaded
    assert len(pd.read_csv(out / "throughput.csv")) == n_tp
    assert all(p.stat().st_mtime_ns == t for p, t in mtimes.items())

    lost = G.chunk_paths(out, "train_l1")[1]
    before = pd.read_parquet(lost)
    lost.unlink()
    summary = run_gen(env, out, "--stage", "train_l1")
    assert summary["stages"]["train_l1"]["chunks_written"] == 1
    assert len(pd.read_csv(out / "throughput.csv")) == n_tp + 1
    pd.testing.assert_frame_equal(pd.read_parquet(lost), before)  # same seeds, same samples


def test_changed_settings_are_refused(env, tmp_path):
    out = tmp_path / "copy"
    shutil.copytree(env["out"], out)
    with pytest.raises(SystemExit, match="different settings"):
        run_gen(env, out, "--stage", "test", "--seed", "1")
    with pytest.raises(SystemExit, match="must not exceed"):
        run_gen(env, out, "--stage", "test", "--max_model_len", "4")


def test_limit_prompts_then_full_run_extends_the_partial_chunk(env, tmp_path):
    out = tmp_path / "limited"
    run_gen(env, out, "--stage", "test", "--limit_prompts", "3", "--no_save_text")
    small = G.read_stage(out, "test")
    assert len(small) == 3 * 20 and "response" not in small.columns
    run_gen(env, out, "--stage", "test", "--no_save_text")
    full = G.read_stage(out, "test")
    assert len(full) == targets()["test"] * 20
    assert full.drop_duplicates("rank")["prompt_hash"].head(3).tolist() == small.drop_duplicates("rank")["prompt_hash"].tolist()
    assert run_gen(env, out, "--stage", "test", "--limit_prompts", "3", "--no_save_text")["nothing_to_do"]


def test_chunk_callback_runs_after_each_chunk_is_written(env, tmp_path):
    out = tmp_path / "callback"
    args = generate.build_parser().parse_args([
        *env["base"], "--out_dir", str(out), "--stage", "test",
        "--limit_prompts", "3", "--chunk_prompts", "1", "--no_save_text",
    ])
    completed = []

    def checkpoint(path):
        assert path.is_file()
        assert G.read_chunk_meta(path)["n_rows"] == 20
        assert len(pd.read_csv(out / "throughput.csv")) == len(completed) + 1
        assert (out / "prompts_test.parquet").is_file()
        completed.append(path)

    summary = generate.run(args, on_chunk_complete=checkpoint)
    assert summary["stages"]["test"]["chunks_written"] == 3
    assert len(completed) == 3
    assert all(path.is_file() for path in completed)
    assert all(path.parent.name == "test" for path in completed)


def test_chunk_callback_failure_stops_run_and_rerun_skips_completed_chunk(env, tmp_path):
    out = tmp_path / "callback_failure"
    args = generate.build_parser().parse_args([
        *env["base"], "--out_dir", str(out), "--stage", "test",
        "--limit_prompts", "2", "--chunk_prompts", "1",
    ])

    def fail(_path):
        raise RuntimeError("commit failed")

    with pytest.raises(RuntimeError, match="commit failed"):
        generate.run(args, on_chunk_complete=fail)
    completed = []
    summary = generate.run(args, on_chunk_complete=completed.append)
    assert summary["stages"]["test"]["chunks_written"] == 1
    assert [path.name for path in completed] == ["chunk_00001.parquet"]


def test_modal_wrapper_passes_volume_paths_and_commits(monkeypatch, tmp_path):
    pytest.importorskip("modal")
    from scripts import modal_generate

    calls = []

    class FakeVolume:
        def reload(self):
            calls.append("reload")

        def commit(self):
            calls.append("commit")

    def fake_run(args, on_chunk_complete):
        assert args.data_dir == "/data/processed"
        assert args.out_dir == "/data/qwen_gen"
        assert args.stage == ["test", "train_l1"]
        assert args.backend == "vllm"
        assert args.attention_backend == "TRITON_ATTN"
        assert args.limit_prompts == 2
        on_chunk_complete(tmp_path / "chunk.parquet")
        return {"ok": True}

    monkeypatch.setattr(modal_generate, "volume", FakeVolume())
    monkeypatch.setattr(generate, "run", fake_run)
    result = modal_generate.generate_remote.local(
        stages="test train_l1", model="model", max_tokens=8, max_model_len=128,
        max_prompt_tokens=120, gpu_mem=0.85, chunk_gens=20, chunk_prompts=None,
        seed=0, size_scale=1.0, limit_prompts=2,
    )
    assert result == {"ok": True}
    assert calls == ["reload", "commit", "commit"]


def test_modal_launcher_spawns_detached_and_reports_monitoring(monkeypatch, capsys):
    pytest.importorskip("modal")
    from contextlib import contextmanager
    from scripts import modal_generate

    calls = []

    class FakeApp:
        app_id = "ap-test"

        @contextmanager
        def run(self, *, detach):
            calls.append(("run", detach))
            yield
            calls.append(("exit",))

        def get_dashboard_url(self):
            return "https://modal.com/id/ap-test"

    class FakeRemote:
        def spawn(self, **kwargs):
            calls.append(("spawn", kwargs))
            return types.SimpleNamespace(object_id="fc-test")

    monkeypatch.setattr(modal_generate, "app", FakeApp())
    monkeypatch.setattr(modal_generate, "generate_remote", FakeRemote())
    modal_generate.launch(["--stages", "test train_l1", "--limit-prompts", "2"])
    assert calls[0] == ("run", True)
    assert calls[1][0] == "spawn"
    assert calls[1][1]["stages"] == "test train_l1"
    assert calls[1][1]["limit_prompts"] == 2
    assert calls[1][1]["chunk_gens"] == 4000
    assert calls[2] == ("exit",)
    output = capsys.readouterr().out
    assert "https://modal.com/id/ap-test" in output
    assert "fc-test" in output
    assert "modal app logs ap-test -f" in output


# ----------------------------------------------------------------------------- vLLM adapter


class _SamplingParams:
    def __init__(self):
        self.n, self.max_tokens, self.seed = 1, 16, None
        self.temperature, self.top_p, self.top_k, self.repetition_penalty = 0.7, 0.8, 20, 1.05


class _LLM:
    """Records the calls the vLLM backend makes; returns outputs in vLLM's structure."""

    instances: list = []
    fail: str | None = None

    def __init__(self, **kwargs):
        if _LLM.fail:
            raise RuntimeError(_LLM.fail)
        self.kwargs, self.calls = kwargs, []
        _LLM.instances.append(self)

    def get_default_sampling_params(self):
        return _SamplingParams()

    def generate(self, prompts, sampling_params, use_tqdm=True):
        self.calls.append((prompts, sampling_params))
        outs = []
        for prompt, sp in zip(prompts, sampling_params, strict=True):
            rng = np.random.default_rng(sp.seed)
            comps = []
            for k in range(sp.n):
                L = int(rng.integers(1, sp.max_tokens + 1))
                comps.append(types.SimpleNamespace(index=k, token_ids=list(range(L)), text=f"sample {k}",
                                                   finish_reason="length" if L == sp.max_tokens else "stop"))
            outs.append(types.SimpleNamespace(prompt_token_ids=prompt["prompt_token_ids"], outputs=comps[::-1]))
        return outs


@pytest.fixture
def fake_vllm(monkeypatch):
    mod = types.ModuleType("vllm")
    mod.LLM, mod.SamplingParams, mod.__version__ = _LLM, _SamplingParams, "test"
    monkeypatch.setitem(sys.modules, "vllm", mod)
    monkeypatch.setattr(generate, "_vllm_installed", lambda: True)
    monkeypatch.setattr(generate, "_cuda_available", lambda: True)
    _LLM.instances, _LLM.fail = [], None
    yield _LLM
    _LLM.fail = None


def test_vllm_backend_requests(env, tmp_path, fake_vllm):
    out = tmp_path / "vllm"
    summary = run_gen(env, out, "--stage", "test", "--backend", "vllm", "--gpu_mem", "0.8",
                      "--attention_backend", "TRITON_ATTN")
    assert summary["backend"] == "vllm"
    (llm,) = fake_vllm.instances
    assert llm.kwargs["dtype"] == "half" and llm.kwargs["gpu_memory_utilization"] == 0.8
    assert llm.kwargs["attention_backend"] == "TRITON_ATTN"
    assert llm.kwargs["max_model_len"] == env["max_prompt"] + MAX_TOKENS and llm.kwargs["seed"] == 0
    df = G.read_stage(out, "test")
    assert len(df) == targets()["test"] * 20 and len(llm.calls) == len(G.chunk_paths(out, "test"))
    prompts = [p for call in llm.calls for p in call[0]]
    params = [sp for call in llm.calls for sp in call[1]]
    first = df.drop_duplicates("rank")
    assert all(sp.n == 20 and sp.max_tokens == MAX_TOKENS for sp in params)  # one request per prompt
    np.testing.assert_array_equal([sp.seed for sp in params], generate.request_seeds(0, "test", first["prompt_hash"]))
    pool = G.unique_prompts(env["data"], "test", 0).set_index("prompt_hash")["prompt"]
    ids, _, _ = generate.encode_prompts(env["tok"], pool.loc[first["prompt_hash"]].tolist())
    assert [p["prompt_token_ids"] for p in prompts] == ids
    # outputs are re-sorted by sample index; resp_len = len(token_ids)
    assert (df["response"] == "sample " + df["sample_idx"].astype(str)).all()
    np.testing.assert_array_equal(df["censored"], df["resp_len"] == MAX_TOKENS)
    assert json.loads((out / "sessions.jsonl").read_text().splitlines()[-1])["backend"] == "vllm"


def test_auto_backend_falls_back_to_hf(env, tmp_path, fake_vllm, capsys, monkeypatch):
    fake_vllm.fail = "no kernel image is available for execution on the device"
    summary = run_gen(env, tmp_path / "a", "--stage", "val", "--backend", "auto")
    assert summary["backend"] == "hf" and "vLLM failed to start" in summary["fallback_reason"]
    assert "using Hugging Face transformers generate because vLLM failed to start" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="no kernel image"):
        run_gen(env, tmp_path / "b", "--stage", "val", "--backend", "vllm")
    monkeypatch.setattr(generate, "_vllm_installed", lambda: False)
    summary = run_gen(env, tmp_path / "c", "--stage", "val", "--backend", "auto")
    assert summary["backend"] == "hf" and summary["fallback_reason"] == "vLLM is not installed"


def test_hf_backend_refuses_silent_cpu_run(env, tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(generate, "_resolve_device", lambda name: torch.device("cpu"))
    with pytest.raises(SystemExit, match="no GPU is visible"):
        run_gen(env, tmp_path / "x", "--stage", "val", "--device", "auto")


# ----------------------------------------------------------------------------- make_arms.py


def test_make_arms_schema_budget_and_nesting(env, tmp_path):
    out, tg = tmp_path / "arms", targets()
    summary = make_arms.main(["--gen_dir", str(env["out"]), "--data_dir", str(env["data"]), "--out_dir", str(out)])
    assert all(a["written"] and a["complete"] and not a["full_design"] for a in summary["arms"].values())
    l1 = G.read_stage(env["out"], "train_l1").set_index("prompt_hash")
    reps = {s: G.prompt_table(env["data"], s).set_index("prompt_hash")["prompt"] for s in ("train", "val", "test")}
    frames = {}
    for arm, (stage, k) in G.ARMS.items():
        for split in ("train", "val", "test"):
            df = pd.read_parquet(out / arm / f"{split}.parquet")
            frames[arm, split] = df
            assert list(df.columns) == make_arms.ARM_COLUMNS
            assert df["conversation_id"].is_unique
            assert (df["conversation_id"] == df["prompt_hash"] + "-" + df["sample_idx"].astype(str)).all()
            assert (df["model"] == G.MODEL_TAG).all()
            assert df["prompt_len"].dtype == np.int32 and df["resp_len"].dtype == np.int32
            assert df["sample_idx"].dtype == np.int32 and df["censored"].dtype == bool
            assert (df["prompt"].to_numpy() == reps[split].loc[df["prompt_hash"]].to_numpy()).all()
        train = frames[arm, "train"]
        assert len(train) == tg[stage] * k == tg["train_l1"]  # equal generation budget across arms
        assert train.groupby("prompt_hash")["sample_idx"].nunique().eq(k).all()
        ranks = l1.loc[train["prompt_hash"].unique(), "rank"]
        assert set(ranks) == set(range(tg[stage]))  # the first n prompts of the permutation
        assert (train["prompt_len"].to_numpy() == l1.loc[train["prompt_hash"], "prompt_len_qwen"].to_numpy()).all()
    for split, n in (("val", tg["val"] * 4), ("test", tg["test"] * 20)):
        assert len(frames["arm_1x", split]) == n
        for arm in ("arm_4x", "arm_20x"):
            pd.testing.assert_frame_equal(frames[arm, split], frames["arm_1x", split])
    assert json.loads((out / "arms_summary.json").read_text())["arms"]["arm_20x"]["train"]["n_rows"] == tg["train_l1"]


def test_make_arms_on_partial_generation(env, tmp_path):
    gen = tmp_path / "partial"
    for s in ("test", "train_l1", "train_l4"):
        shutil.copytree(env["out"] / s, gen / s)
    G.chunk_paths(gen, "train_l4")[-1].unlink()  # train_l4 unfinished
    out = tmp_path / "arms"
    summary = make_arms.main(["--gen_dir", str(gen), "--data_dir", str(env["data"]), "--out_dir", str(out)])
    a1, a4, a20 = (summary["arms"][a] for a in ("arm_1x", "arm_4x", "arm_20x"))
    assert a1["written"] and a1["train"]["complete"] and not a1["complete"] and a1["missing_splits"] == ["val"]
    assert a4["written"] and not a4["train"]["complete"] and 0 < a4["train"]["n_prompts"] < targets()["train_l4"]
    assert not a20["written"] and a20["missing_stages"] == ["train_l20"]
    assert not (out / "arm_1x" / "val.parquet").exists() and not (out / "arm_20x").exists()
    assert len(pd.read_parquet(out / "arm_4x" / "train.parquet")) == 4 * a4["train"]["n_prompts"]


# ----------------------------------------------------------------------------- analyze_gen.py


def test_analyze_gen_outputs(env, tmp_path):
    out = tmp_path / "analysis"
    res = analyze_gen.main(["--gen_dir", str(env["out"]), "--out_dir", str(out), "--n_boot", "50"])
    for name in ("gen_summary.json", "per_prompt_test.csv", "stage_summary.csv", "throughput_summary.csv",
                 "length_hist_test.pdf", "length_hist_test.png"):
        assert (out / name).exists(), name
    t = res["test"]
    assert t["n_prompts"] == targets()["test"] and t["n_responses"] == targets()["test"] * 20
    assert t["responses_per_prompt"] == [20, 20] and t["cap"] == MAX_TOKENS
    assert 0 <= t["length"]["censored_share"] <= 1 and t["length"]["max"] <= MAX_TOKENS
    vd = t["variance_log1p_length"]
    assert 0 <= vd["icc"] <= 1 and abs(vd["ss_share_between"] + vd["ss_share_within"] - 1) < 1e-9
    assert {"tau_r0_r1", "tau_mean_rest_r0", "tau_r0_r1_ci95"} <= set(t["resampling_ceiling"])
    stages = pd.read_csv(out / "stage_summary.csv")
    assert stages["stage"].tolist() == list(G.STAGE_ORDER) and stages["complete"].all()
    pp = pd.read_csv(out / "per_prompt_test.csv")
    assert len(pp) == targets()["test"] and (pp["n"] == 20).all()
    tp = res["throughput"]
    assert tp["available"] and tp["reference"]["stage"] == "test" and tp["reference"]["backend"] == "hf"
    assert tp["gpu_hours_main"] > 0 and tp["gpu_hours_main_plus_val"] > tp["gpu_hours_main"]
    assert set(tp["stage_rate_source"].values()) == {"measured"}
    first_test_chunk = 4 * 20  # the session's first chunk is left out of the steady-state rate
    assert tp["reference"]["n_gen_steady"] == targets()["test"] * 20 - first_test_chunk
    assert res["prompt_filter"]["train"]["n_dropped_too_long"] > 0
    assert json.loads((out / "gen_summary.json").read_text())["throughput"]["budget_main"] == 122_000


def test_shards_split_the_chunks_between_workers(env, tmp_path):
    out = tmp_path / "shards"
    full = {p.name for p in G.chunk_paths(env["out"], "train_l1")}
    run_gen(env, out, "--stage", "train_l1", "--shard", "0/2")
    assert {p.name for p in G.chunk_paths(out, "train_l1")} == {n for n in full if int(n[6:11]) % 2 == 0}
    run_gen(env, out, "--stage", "train_l1", "--shard", "1/2")
    assert {p.name for p in G.chunk_paths(out, "train_l1")} == full and len(full) > 1
    keys = ["prompt_hash", "rank", "sample_idx"]
    a = G.read_stage(out, "train_l1")[keys].sort_values(keys).reset_index(drop=True)
    b = G.read_stage(env["out"], "train_l1")[keys].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    with pytest.raises(SystemExit, match="shard"):
        run_gen(env, out, "--stage", "train_l1", "--shard", "2/2")


def test_prepare_accepts_a_larger_training_design(env, tmp_path):
    from lenrank.gen.prepare_experiment import prepare

    big = tmp_path / "big"
    run_gen(env, big, "--stage", "train_l1", "train_l4", "train_l20", "--size_scale", str(1.5 * SCALE))
    for name in ("val", "test"):
        shutil.copytree(env["out"] / name, big / name)
    report = prepare(big, env["data"], tmp_path / "arms", cap=MAX_TOKENS, train_scale=1.5 * SCALE, eval_scale=SCALE)
    assert len(pd.read_parquet(tmp_path / "arms" / "arm_1x" / "train.parquet")) == G.stage_target(G.STAGES["train_l1"], 1.5 * SCALE)
    assert len(pd.read_parquet(tmp_path / "arms" / "arm_20x" / "train.parquet")) == 20 * G.stage_target(G.STAGES["train_l20"], 1.5 * SCALE)
    assert len(pd.read_parquet(tmp_path / "arms" / "arm_1x" / "test.parquet")) == 20 * G.stage_target(G.STAGES["test"], SCALE)
    assert set(report["output_sha256"]) == set(G.ARMS)
    with pytest.raises(ValueError, match="scale"):
        prepare(big, env["data"], tmp_path / "arms2", cap=MAX_TOKENS, train_scale=SCALE, eval_scale=SCALE)


def test_scale_up_request_and_generation_arguments(tmp_path):
    pytest.importorskip("modal")
    from scripts import modal_scale_up as S

    args = generate.build_parser().parse_args(S.gen_argv("/data/x", 4, "3/10"))
    assert (args.size_scale, args.shard, args.stage, args.backend) == (4.0, "3/10", list(S.TRAIN), "vllm")
    assert (args.max_tokens, args.max_prompt_tokens, args.max_model_len, args.seed, args.chunk_gens) == (2048, 2048, 4096, 0, 4000)
    assert generate.build_parser().parse_args(S.gen_argv("/data/x", 4)).shard is None
    path = tmp_path / "request.json"
    path.write_text(json.dumps({"actions": ["measure_cost", "generate"]}))
    request = S.load_request(path)
    assert (request["gen_name"], request["arms_name"], request["size_scale"], request["shards"]) == ("qwen_gen_x4", "qwen_arms_v2", 4.0, 10)
    for bad in ({"actions": []}, {"actions": ["train"]}, {"actions": ["generate"], "gen_name": "qwen_gen"},
                {"actions": ["generate"], "arms_name": "a/b"}):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            S.load_request(path)


def test_stage_configs_are_written_once_before_parallel_workers(env, tmp_path, monkeypatch):
    out = tmp_path / "once"
    args = generate.build_parser().parse_args([*env["base"], "--out_dir", str(out), "--stage", "train_l1", "train_l4"])
    configs = generate.write_stage_configs(args)
    assert [c["stage"] for c in configs] == ["train_l1", "train_l4"]
    paths = [out / s / generate.STAGE_CONFIG for s in ("train_l1", "train_l4")]
    before = [p.read_bytes() for p in paths]
    assert not G.chunk_paths(out, "train_l1")  # nothing is generated here
    # A worker that starts later finds its settings already there and leaves the file alone.
    monkeypatch.setattr(generate, "_utc_now", lambda: "2099-01-01T00:00:00Z")
    run_gen(env, out, "--stage", "train_l1", "--shard", "0/2")
    assert [p.read_bytes() for p in paths] == before
    with pytest.raises(SystemExit, match="different settings"):
        run_gen(env, out, "--stage", "train_l1", "--seed", "1")


def test_unreadable_stage_config_is_rewritten(env, tmp_path):
    out = tmp_path / "torn"
    (out / "train_l1").mkdir(parents=True)
    (out / "train_l1" / generate.STAGE_CONFIG).write_text("")  # a reader caught another worker's write half way
    run_gen(env, out, "--stage", "train_l1", "--shard", "0/2")
    saved = json.loads((out / "train_l1" / generate.STAGE_CONFIG).read_text())
    assert saved["n_prompts"] == targets()["train_l1"] and G.chunk_paths(out, "train_l1")
