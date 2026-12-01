"""Matched-prompt visualization tests without model or Modal dependencies."""
import json

import numpy as np
import pandas as pd
import pytest

from lenrank.gen.plot_lengths import histogram_edges, main, sample_prompts


@pytest.fixture
def arms(tmp_path):
    for arm, k in (("1x", 1), ("4x", 4), ("20x", 20)):
        rows = [{"prompt_hash": f"h{i:02}", "prompt": f"Prompt {i}: literal $x$ and a long question " * 10,
                 "sample_idx": j, "resp_len": i * 64 + j, "censored": j == 19}
                for i in range({"1x": 14, "4x": 12, "20x": 10}[arm]) for j in range(k)]
        directory = tmp_path / f"arm_{arm}"
        directory.mkdir()
        pd.DataFrame(rows).to_parquet(directory / "train.parquet", index=False)
    return tmp_path


def test_sample_is_unique_matched_and_independent_of_row_order(arms):
    selected, frames = sample_prompts(arms, seed=3)
    assert len(set(selected)) == 9
    assert sample_prompts(arms, seed=4)[0] != selected
    for arm, k in (("1x", 1), ("4x", 4), ("20x", 20)):
        assert set(frames[arm]["prompt_hash"]) == set(selected)
        assert frames[arm].groupby("prompt_hash").size().eq(k).all()
        path = arms / f"arm_{arm}" / "train.parquet"
        pd.read_parquet(path).sample(frac=1, random_state=7).to_parquet(path, index=False)
    assert sample_prompts(arms, seed=3)[0] == selected


@pytest.mark.parametrize("panel", [1, 5, 9])
def test_resample_replaces_only_requested_panel_with_a_new_matched_prompt(arms, panel):
    original, _ = sample_prompts(arms, seed=3)
    selected, frames = sample_prompts(arms, seed=3, resample_panel=panel)
    assert selected[panel - 1] not in original
    assert [i + 1 for i, (a, b) in enumerate(zip(original, selected)) if a != b] == [panel]
    assert sample_prompts(arms, seed=3, resample_panel=panel)[0] == selected
    for arm, k in (("1x", 1), ("4x", 4), ("20x", 20)):
        assert set(frames[arm]["prompt_hash"]) == set(selected)
        assert frames[arm].groupby("prompt_hash").size().eq(k).all()


def test_resample_rejects_invalid_panel_and_exhausted_pool(arms):
    with pytest.raises(ValueError, match="between 1 and 9"):
        sample_prompts(arms, resample_panel=0)
    path = arms / "arm_20x" / "train.parquet"
    df = pd.read_parquet(path)
    df[df["prompt_hash"] != "h09"].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="at least ten"):
        sample_prompts(arms, resample_panel=5)


@pytest.mark.parametrize("problem", ["missing_prompt", "duplicate", "missing_sample", "changed_length"])
def test_invalid_or_non_nested_arms_fail(arms, problem):
    path = arms / "arm_4x" / "train.parquet"
    df = pd.read_parquet(path)
    if problem == "missing_prompt":
        df = df[df["prompt_hash"] != "h00"]
    elif problem == "duplicate":
        df = pd.concat([df, df.iloc[:1]], ignore_index=True)
    elif problem == "missing_sample":
        df = df.iloc[1:]
    else:
        df["resp_len"] += 1
    df.to_parquet(path, index=False)
    with pytest.raises(ValueError):
        sample_prompts(arms)


def test_bucket_boundaries_include_zero_constant_and_maximum():
    for lengths in (np.array([0]), np.array([64, 64]), np.array([13, 135, 2048])):
        edges = histogram_edges(lengths, 64)
        assert (np.diff(edges) == 64).all()
        assert edges[0] == 0
        assert edges[0] <= lengths.min() <= lengths.max() < edges[-1]
        assert np.histogram(lengths, bins=edges)[0].sum() == len(lengths)
    with pytest.raises(ValueError, match="positive"):
        histogram_edges(np.array([1]), 0)


def test_cli_writes_six_grids_full_prompts_and_matched_rows(arms, tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    figures = []
    original = Figure.savefig

    def capture(self, path, *args, **kwargs):
        if str(path).endswith(".png"):
            figures.append(self)
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    out = tmp_path / "plots"
    result = main(["--arms_dir", str(arms), "--out_dir", str(out), "--seed", "3", "--bin_width", "32",
                   "--resample_panel", "5"])
    assert len(figures) == 6 and all(len(fig.axes) == 9 for fig in figures)
    for fig, (arm, kind) in zip(figures, [(a, k) for a in ("1x", "4x", "20x")
                                        for k in ("histogram", "boxplot")]):
        assert fig.texts[0].get_text() == f"{arm} training arm: response-length {kind}s"
        assert [ax.get_title(loc="left") for ax in fig.axes] == [f"Prompt {i}" for i in range(1, 10)]
    assert len(list(out.glob("*.png"))) == 6
    assert len(list(out.glob("*.pdf"))) == 7
    manifest = json.loads((out / "sampled_prompts.json").read_text())
    assert manifest == result
    assert manifest["resample_panel"] == 5
    assert all(len(p["prompt"]) > 235 for p in manifest["prompts"])
    expected_edges = manifest["prompts"][0]["bin_edges"]
    assert all(p["bin_edges"] == expected_edges for p in manifest["prompts"])
    rows = pd.read_csv(out / "sampled_responses.csv")
    assert rows.groupby("arm").size().to_dict() == {"1x": 9, "4x": 36, "20x": 180}
    for arm_index in range(3):
        for panel in range(9):
            hist = figures[2 * arm_index].axes[panel]
            box = figures[2 * arm_index + 1].axes[panel]
            assert hist.get_xlim() == box.get_xlim() == (0, expected_edges[-1])
            np.testing.assert_array_equal([patch.get_x() for patch in hist.patches], expected_edges[:-1])
            assert all(patch.get_width() == 32 for patch in hist.patches)
            assert sum(patch.get_height() for patch in hist.patches) == (1, 4, 20)[arm_index]
            assert len(box.collections[0].get_offsets()) + len(box.collections[1].get_offsets()) == (1, 4, 20)[arm_index]
