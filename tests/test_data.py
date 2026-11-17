"""End-to-end tests for the data pipeline: synthetic raw -> prepare -> analyze.

The raw files mimic LMSYS-Chat-1M (Zheng et al., ICLR 2024); the label tokenizer is the tiny
word-level tokenizer from lenrank.testing_utils, so token counts equal whitespace word counts.
Filter decisions are re-derived here with plain Python (independent of the pyarrow kernels).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lenrank.data import analyze as an
from lenrank.data import prepare as prep
from lenrank.data.synthetic import CAP_LEN, CAP_MODEL, RAW_SCHEMA, write_synthetic
from lenrank.testing_utils import build_tiny_tokenizer

N_RAW = 3000
SPLIT_NAMES = ("train", "val", "test")
FILTER_STEPS = ["raw", "first_turn_user_assistant", "english", "nonempty", "not_error"]


def test_modal_prepare_publishes_complete_splits_without_overwriting(monkeypatch, tmp_path):
    pytest.importorskip("modal")
    from scripts import modal_prepare

    calls = []

    class FakeVolume:
        def reload(self):
            calls.append("reload")

        def commit(self):
            assert (tmp_path / "processed" / "train.parquet").exists()
            calls.append("commit")

    def fake_prepare(files, staging):
        assert files == ["raw.parquet"]
        assert not (tmp_path / "processed").exists()
        staging.mkdir()
        (staging / "train.parquet").write_text("prepared")
        return {"splits": {"train": 1}, "funnel": []}

    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.setattr(modal_prepare, "volume", FakeVolume())
    monkeypatch.setattr(modal_prepare, "volume_root", tmp_path)
    monkeypatch.setattr(prep, "resolve_input_files", lambda source, glob: ["raw.parquet"])
    monkeypatch.setattr(prep, "prepare", fake_prepare)
    result = modal_prepare.prepare_remote.local()
    assert result["splits"] == {"train": 1}
    assert calls == ["reload", "commit"]
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        modal_prepare.prepare_remote.local()


def _is_error_reply(text: str) -> bool:
    return (
        "NETWORK ERROR DUE TO HIGH TRAFFIC" in text
        or re.search(r"\(error_code:\s*\d+", text) is not None
        or "$MODERATION$" in text
        or "YOUR INPUT VIOLATES OUR CONTENT MODERATION GUIDELINES" in text
        or text.rstrip().endswith("▌")
    )


def _reference(raw_rows: list[dict]) -> tuple[dict[str, int], list[dict], set[str]]:
    """Plain-Python funnel: counts per step, surviving rows, and ids of rows that must be dropped."""
    counts = Counter()
    kept, dropped = [], set()
    for r in raw_rows:
        counts["raw"] += 1
        conv = r["conversation"] or []
        if len(conv) < 2 or conv[0]["role"] != "user" or conv[1]["role"] != "assistant":
            dropped.add(r["conversation_id"])
            continue
        counts["first_turn_user_assistant"] += 1
        if r["language"] != "English":
            dropped.add(r["conversation_id"])
            continue
        counts["english"] += 1
        prompt, reply = conv[0]["content"] or "", conv[1]["content"] or ""
        if not prompt.strip() or not reply.strip():
            dropped.add(r["conversation_id"])
            continue
        counts["nonempty"] += 1
        if _is_error_reply(reply):
            dropped.add(r["conversation_id"])
            continue
        counts["not_error"] += 1
        kept.append(
            {
                "conversation_id": r["conversation_id"],
                "model": r["model"],
                "prompt": prompt,
                "prompt_hash": prep.prompt_hash(prompt),
                "prompt_len": len(prompt.split()),
                "resp_len": len(reply.split()),
            }
        )
    return dict(counts), kept, dropped


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    root = tmp_path_factory.mktemp("data_pipeline")
    raw_paths = write_synthetic(root / "raw", n=N_RAW, seed=0, n_files=3)
    tok_dir = root / "tok"
    build_tiny_tokenizer(tok_dir)
    proc, ana = root / "processed", root / "analysis"
    stats = prep.main(
        [
            "--source", "parquet", "--input_glob", str(root / "raw" / "*.parquet"), "--out_dir", str(proc),
            "--label_tokenizer", str(tok_dir), "--batch_size", "256", "--read_rows", "400",
        ]
    )
    summary = an.main(
        ["--data_dir", str(proc), "--out_dir", str(ana), "--top_k", "6", "--min_groups", "20", "--n_boot", "30"]
    )
    raw_rows = pa.concat_tables([pq.read_table(p) for p in raw_paths]).to_pylist()
    ref_counts, ref_kept, ref_dropped = _reference(raw_rows)
    splits = {s: pd.read_parquet(proc / f"{s}.parquet") for s in SPLIT_NAMES}
    return SimpleNamespace(
        root=root, raw_paths=raw_paths, tok_dir=tok_dir, proc=proc, ana=ana, stats=stats, summary=summary,
        ref_counts=ref_counts, ref_kept=pd.DataFrame(ref_kept), ref_dropped=ref_dropped, splits=splits,
        all=pd.concat([df.assign(split=s) for s, df in splits.items()], ignore_index=True),
        dups=pd.read_parquet(proc / "duplicates.parquet"),
    )


# ----------------------------------------------------------------------------- synthetic + outputs


def test_synthetic_schema(pipe):
    for p in pipe.raw_paths:
        schema = pq.read_schema(p)
        assert schema.remove_metadata().equals(RAW_SCHEMA)
        assert pq.ParquetFile(p).num_row_groups > 1


def test_outputs_exist(pipe):
    for name in ("train.parquet", "val.parquet", "test.parquet", "duplicates.parquet", "prep_stats.json"):
        assert (pipe.proc / name).stat().st_size > 0
    for name in (
        "per_model_summary.csv", "length_hist.pdf", "length_hist.png", "noise_ceiling.json",
        "noise_ceiling.csv", "cross_model_corr.csv", "data_summary.json",
    ):
        assert (pipe.ana / name).stat().st_size > 0


def test_processed_schema_exact(pipe):
    for s in SPLIT_NAMES:
        assert pq.read_schema(pipe.proc / f"{s}.parquet").remove_metadata().equals(prep.PROCESSED_SCHEMA)
    assert pq.read_schema(pipe.proc / "duplicates.parquet").remove_metadata().equals(prep.DUPLICATES_SCHEMA)


# ----------------------------------------------------------------------------- funnel


def test_funnel_matches_independent_reference(pipe):
    funnel = {row["step"]: row["kept"] for row in pipe.stats["funnel"]}
    for step in FILTER_STEPS:
        assert funnel[step] == pipe.ref_counts[step], step
    # Every word-level reply that survives the text filters has >= 1 token.
    assert funnel["resp_len_ge_1"] == funnel["not_error"]
    # The synthetic data exercises every text filter.
    for row in pipe.stats["funnel"][1:5]:
        assert row["dropped"] > 0, row["step"]


def test_funnel_arithmetic(pipe):
    funnel = pipe.stats["funnel"]
    assert [r["step"] for r in funnel] == list(prep.FUNNEL_DESCRIPTIONS)
    for prev, cur in zip(funnel, funnel[1:]):
        assert cur["dropped"] == prev["kept"] - cur["kept"] >= 0
    n_filtered, n_dedup = funnel[-2]["kept"], funnel[-1]["kept"]
    assert sum(pipe.stats["splits"].values()) == n_dedup == len(pipe.all)
    per_model = pipe.stats["per_model"]
    assert sum(c["total"] for c in per_model.values()) == n_dedup
    for c in per_model.values():
        assert c["train"] + c["val"] + c["test"] == c["total"]
    # Rows in repeated groups = rows removed by dedup + one kept row per group.
    d = pipe.stats["duplicates"]
    assert d["n_rows"] == len(pipe.dups) == n_filtered - n_dedup + d["n_groups"]


def test_bad_rows_removed(pipe):
    ids = set(pipe.all["conversation_id"])
    assert not ids & pipe.ref_dropped
    english = {r["conversation_id"] for r in pa.concat_tables([pq.read_table(p) for p in pipe.raw_paths]).to_pylist()
               if r["language"] == "English"}
    assert ids <= english


def test_rows_and_token_counts_match_reference(pipe):
    ref = pipe.ref_kept.drop_duplicates(["prompt_hash", "model"], keep="first").set_index("conversation_id")
    out = pipe.all.set_index("conversation_id")
    assert set(out.index) == set(ref.index)
    joined = out.join(ref.add_suffix("_ref"))
    # Word-level tokenizer without special tokens: token count == number of words.
    assert (joined["prompt_len"] == joined["prompt_len_ref"]).all()
    assert (joined["resp_len"] == joined["resp_len_ref"]).all()
    assert (joined["prompt"] == joined["prompt_ref"]).all()
    assert (out["resp_len"] >= 1).all()


# ----------------------------------------------------------------------------- hashing, dedup, splits


def test_prompt_hash_normalization(pipe):
    base = prep.prompt_hash("write a story about music")
    for variant in [
        "Write a story about music", "WRITE A STORY ABOUT MUSIC", "  write a  story\nabout music \n",
        "write a story about music", "ｗｒｉｔｅ a story about music",
    ]:
        assert prep.prompt_hash(variant) == base
    assert prep.prompt_hash("write a story about food") != base
    recomputed = [prep.prompt_hash(p) for p in pipe.all["prompt"]]
    assert recomputed == pipe.all["prompt_hash"].tolist()


def test_no_prompt_hash_across_splits(pipe):
    hashes = {s: set(df["prompt_hash"]) for s, df in pipe.splits.items()}
    assert not hashes["train"] & hashes["val"]
    assert not hashes["train"] & hashes["test"]
    assert not hashes["val"] & hashes["test"]


def test_split_rule_and_fractions(pipe):
    idx = prep.assign_splits(pipe.all["prompt_hash"].tolist(), (0.8, 0.1, 0.1))
    assert (np.asarray(SPLIT_NAMES)[idx] == pipe.all["split"].to_numpy()).all()
    frac = pipe.all["split"].value_counts(normalize=True)
    assert 0.7 < frac["train"] < 0.9 and 0.04 < frac["val"] < 0.16 and 0.04 < frac["test"] < 0.16
    assert pipe.stats["split_thresholds"] == [8000, 9000]
    with pytest.raises(ValueError):
        prep.split_thresholds((0.8, 0.1, 0.2))


def test_dedup_keeps_first_row_per_prompt_and_model(pipe):
    assert not pipe.all.duplicated(["prompt_hash", "model"]).any()
    first = pipe.ref_kept.drop_duplicates(["prompt_hash", "model"], keep="first")
    assert set(first["conversation_id"]) == set(pipe.all["conversation_id"])
    # The same prompt is answered by several models (shared prompts for cross-model analysis).
    assert pipe.all.groupby("prompt_hash")["model"].nunique().max() > 1


def test_duplicates_parquet(pipe):
    ref = pipe.ref_kept
    size = ref.groupby(["prompt_hash", "model"])["resp_len"].transform("size")
    expected = ref.loc[size >= 2]
    got = pipe.dups
    assert len(got) == len(expected)
    assert (got.groupby(["prompt_hash", "model"]).size() >= 2).all()
    key = ["prompt_hash", "model", "resp_len"]
    pd.testing.assert_frame_equal(
        got[key].sort_values(key).reset_index(drop=True), expected[key].sort_values(key).reset_index(drop=True),
        check_dtype=False,
    )
    # Resampling noise: some repeated groups have different reply lengths.
    assert (got.groupby(["prompt_hash", "model"])["resp_len"].nunique() > 1).any()


def test_max_rows_and_file_streaming(pipe, tmp_path):
    stats = prep.prepare(
        [str(p) for p in pipe.raw_paths], tmp_path / "small", label_tokenizer=str(pipe.tok_dir),
        max_rows=1500, batch_size=128, read_rows=300, verbose=False,
    )
    assert stats["funnel"][0]["kept"] == 1500  # crosses the first file boundary (1000 rows)
    assert sum(stats["splits"].values()) == stats["funnel"][-1]["kept"]


def test_token_counter_no_specials_no_truncation(pipe, capfd):
    counter = prep.TokenCounter(str(pipe.tok_dir))
    texts = ["hi hello", "", "hi " * 2000]
    assert counter(texts, batch_size=2).tolist() == [2, 0, 2000]
    counter._backend = None  # Python tokenizer path
    assert counter(texts).tolist() == [2, 0, 2000]
    assert "longer than" not in capfd.readouterr().err


# ----------------------------------------------------------------------------- analysis


def test_cap_detected_on_capped_model_only(pipe):
    summ = pd.read_csv(pipe.ana / "per_model_summary.csv")
    row = summ.set_index("model").loc[CAP_MODEL]
    assert bool(row["cap_suspect"]) and int(row["cap_len_est"]) == CAP_LEN
    assert int(row["modal_len"]) == CAP_LEN and row["modal_share"] > 0.05
    assert row["share_ge_98pct_max"] > 0.05
    others = summ[(summ["model"] != CAP_MODEL) & (summ["n_total"] >= 200)]
    assert len(others) >= 3 and not others["cap_suspect"].astype(bool).any()
    assert CAP_MODEL in pipe.summary["cap_suspect_models"]
    assert (summ[["n_train", "n_val", "n_test"]].sum(axis=1) == summ["n_total"]).all()


def test_noise_ceiling_outputs(pipe):
    nc = json.loads((pipe.ana / "noise_ceiling.json").read_text())
    rows = {r["model"]: r for r in nc["rows"]}
    pooled = rows[an.POOLED]
    assert pooled["n_groups"] == pipe.stats["duplicates"]["n_groups"]
    assert pooled["n_rows"] == pipe.stats["duplicates"]["n_rows"]
    # Repeated prompts are short and generic compared with the whole dataset.
    assert pooled["median_prompt_len_groups"] < pooled["median_prompt_len_model"]
    # The synthetic generator ties length to prompt words, so replies to one prompt agree.
    assert 0.1 < pooled["kendall_tau_b"] < 1.0 and pooled["weighted_pairwise_acc"] > 0.6
    for key in ("kendall_tau_b", "spearman", "weighted_pairwise_acc", "icc_log"):
        assert pooled[f"{key}_lo"] <= pooled[key] <= pooled[f"{key}_hi"]
    assert abs(pooled["within_var_share_log"] + pooled["icc_log"] - 1) < 1e-9
    assert len(nc["rows"]) >= 2  # at least one model passes min_groups=20, plus pooled
    for model, r in rows.items():
        if model != an.POOLED:
            assert r["n_groups"] >= nc["settings"]["min_groups"]
    assert all(g < nc["settings"]["min_groups"] for g in nc["skipped_models_n_groups"].values())
    csv = pd.read_csv(pipe.ana / "noise_ceiling.csv")
    assert len(csv) == len(nc["rows"])


def test_cross_model_and_data_summary(pipe):
    cross = pd.read_csv(pipe.ana / "cross_model_corr.csv")
    k = len(pipe.summary["top_k_models"])
    assert len(cross) == k * (k - 1) // 2
    assert (cross["n_shared"] >= 0).all() and cross["spearman"].dropna().between(-1, 1).all()
    ds = json.loads((pipe.ana / "data_summary.json").read_text())
    assert ds["total"]["rows"] == sum(ds["splits"][s]["rows"] for s in SPLIT_NAMES) == len(pipe.all)
    assert [r["step"] for r in ds["funnel"]] == list(prep.FUNNEL_DESCRIPTIONS)


def test_analysis_robust_to_tiny_models():
    df = pd.DataFrame(
        {
            "model": ["big"] * 300 + ["one"] + ["two"] * 2,
            "prompt_hash": [f"h{i}" for i in range(303)],
            "prompt_len": np.arange(303) % 17 + 1,
            "resp_len": np.r_[np.arange(300) % 97 + 1, 5, 7, 7],
            "split": pd.Categorical(["train"] * 303, categories=list(SPLIT_NAMES)),
        }
    )
    summ = an.summarize_models(df).set_index("model")
    assert len(summ) == 3
    assert np.isnan(summ.loc["one", "spearman_prompt_resp"]) and np.isnan(summ.loc["two", "spearman_prompt_resp"])
    assert not summ.loc["one", "cap_suspect"] and summ.loc["one", "n_total"] == 1
    cross = an.cross_model_corr(df, ["big", "one", "two"], an._spearman, min_shared=1)
    assert cross["n_shared"].eq(0).all()


def test_metrics_fallback_when_module_missing(pipe, monkeypatch, tmp_path):
    import sys

    monkeypatch.setitem(sys.modules, "lenrank.metrics", None)  # makes the import fail
    fns, source = an._metric_functions()
    assert source.startswith("fallback")
    ds = an.analyze(pipe.proc, tmp_path, top_k=4, min_groups=20, n_boot=5, verbose=False)
    assert ds["metrics_source"].startswith("fallback")
    ref = json.loads((pipe.ana / "noise_ceiling.json").read_text())["rows"][-1]
    got = json.loads((tmp_path / "noise_ceiling.json").read_text())["rows"][-1]
    for key in ("kendall_tau_b", "spearman", "weighted_pairwise_acc", "icc_log"):
        assert got[key] == pytest.approx(ref[key], abs=1e-9)  # same seed, same pairs


# ----------------------------------------------------------------------------- statistical helpers


def _wpa_bruteforce(L: np.ndarray, s: np.ndarray) -> float:
    dL = L[:, None] - L[None, :]
    ds = s[:, None] - s[None, :]
    upper = np.triu(np.ones_like(dL, dtype=bool), 1) & (dL != 0)
    w = np.abs(dL)[upper]
    agree = np.sign(dL)[upper] * np.sign(ds)[upper]
    return float(np.sum(w * np.where(agree > 0, 1.0, np.where(agree == 0, 0.5, 0.0))) / w.sum())


def test_fallback_weighted_accuracy_matches_bruteforce():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(2, 60))
        L = rng.integers(1, 12, n).astype(float)  # many ties in lengths
        s = rng.integers(0, 8, n).astype(float)  # many ties in scores
        if np.ptp(L) == 0:
            continue
        assert an._weighted_pairwise_accuracy(L, s) == pytest.approx(_wpa_bruteforce(L, s), abs=1e-12)
    L = rng.integers(1, 500, 200).astype(float)
    assert an._weighted_pairwise_accuracy(L, L) == pytest.approx(1.0)
    if np.unique(L).size == L.size:
        assert an._weighted_pairwise_accuracy(L, -L) == pytest.approx(0.0)
    assert an._weighted_pairwise_accuracy(L, np.zeros_like(L)) == pytest.approx(0.5)


def test_draw_pairs_one_uniform_pair_per_group():
    rng = np.random.default_rng(0)
    codes = np.repeat(np.arange(4), [2, 3, 5, 2])
    rng.shuffle(codes)
    sizes = np.bincount(codes)
    starts = np.cumsum(sizes) - sizes
    order = np.argsort(codes, kind="stable")
    seen = Counter()
    for _ in range(3000):
        a, b = an.draw_pairs(order, starts, sizes, np.arange(4), rng)
        assert (codes[a] == np.arange(4)).all() and (codes[b] == np.arange(4)).all() and (a != b).all()
        seen.update(zip(a[codes[a] == 1].tolist(), b[codes[b] == 1].tolist()))
    # Group of size 3: all 6 ordered pairs, roughly equally often.
    assert len(seen) == 6 and min(seen.values()) > 3000 / 6 * 0.8
    a1, b1 = an.draw_pairs(order, starts, sizes, np.arange(4), np.random.default_rng(7))
    a2, b2 = an.draw_pairs(order, starts, sizes, np.arange(4), np.random.default_rng(7))
    assert (a1 == a2).all() and (b1 == b2).all()


def test_icc_from_pairs():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    assert an.icc_from_pairs(x, x) == pytest.approx(1.0)
    assert abs(an.icc_from_pairs(x, rng.normal(size=5000))) < 0.05
    mu = rng.normal(size=20000)  # between variance 1, within variance 1 -> ICC 0.5
    assert an.icc_from_pairs(mu + rng.normal(size=20000), mu + rng.normal(size=20000)) == pytest.approx(0.5, abs=0.03)


def test_detect_cap_hard_smeared_and_clean():
    rng = np.random.default_rng(0)
    L = np.maximum(1, np.rint(np.exp(rng.normal(np.log(150), 0.9, 20000)))).astype(int)
    assert not an.detect_cap(L)["cap_suspect"]
    hard = an.detect_cap(np.minimum(L, 512))
    assert hard["cap_suspect"] and hard["cap_len_est"] == 512
    assert hard["cap_excess_share"] == pytest.approx(np.mean(L >= 512), abs=0.03)
    # Cap applied in the model's own tokenizer, counted with a different label tokenizer.
    smeared = np.where(L >= 512, np.rint(512 * rng.normal(0.9, 0.04, L.size)), L).astype(int)
    assert an.detect_cap(smeared)["cap_suspect"]
    assert not an.detect_cap(L[:50])["cap_suspect"]
