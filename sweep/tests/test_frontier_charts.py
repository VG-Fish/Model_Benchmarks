"""Tests for sweep/charts.py: top-k ranking, staircase, label placement, and rendering all
four charts from the synthetic results tree."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sweep import charts  # noqa: E402
from sweep import frontier as fx  # noqa: E402
from sweep.tests import synth_results as synth  # noqa: E402


@pytest.fixture(scope="module")
def analysis(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth_charts") / "results"
    synth.write_synthetic_results(root)
    return root, fx.analyse(root)


def test_top_k_ranks_by_layer_then_score(analysis):
    _, an = analysis
    for name, spec in charts.CHARTS.items():
        shown, layers = charts.top_k(an, spec, 15)
        assert 0 < len(shown) <= 15
        keys = [(layers[i], -an.rows[i]["eval_score"]) for i in shown]
        assert keys == sorted(keys)
        # nothing left out ranks ahead of the last one shown
        rest = set(layers) - set(shown)
        assert all(layers[i] >= layers[shown[-1]] for i in rest)
        if spec.only_model:
            assert all(an.rows[i]["model"] == spec.only_model for i in layers)
        else:
            assert all(layers[i] == an.rows[i][f"layer_{spec.frontier}"] for i in layers)


def test_staircase_is_monotone():
    pts = [(10, 0.5), (20, 0.7), (15, 0.65), (30, 0.68), (40, 0.9)]
    path = charts.staircase(pts, higher_x_better=False)
    ys = [y for _, y in path]
    assert ys == sorted(ys) and path[0] == (10, 0.5) and path[-1] == (40, 0.9)
    assert (30, 0.68) not in path  # below the running best: no step for it
    up = charts.staircase([(64, 0.5), (8, 0.9), (32, 0.7)], higher_x_better=True)
    assert [x for x, _ in up][0] == 64 and up[-1] == (8, 0.9)


def test_place_labels_avoids_overlap():
    pts = [(100.0, 100.0), (104.0, 100.0), (100.0, 104.0)]
    sizes = [(120.0, 20.0)] * 3
    out = charts.place_labels(pts, sizes, [0, 1, 2], [8.0] * 3, (0, 0, 600, 400))
    boxes = [(cx - 60, cy - 10, cx + 60, cy + 10) for cx, cy, _ in out]
    for a in range(3):
        for b in range(a + 1, 3):
            assert charts._overlap(boxes[a], boxes[b]) == 0


def test_dodge_spreads_identical_points():
    out = charts.dodge([(50.0, 50.0), (50.0, 50.0), (200.0, 80.0)], 20.0)
    assert out[2] == (200.0, 80.0)
    assert abs(out[0][0] - out[1][0]) == pytest.approx(20.0) and out[0][1] == out[1][1] == 50.0


def test_render_all_charts(analysis, tmp_path):
    root, an = analysis
    out = tmp_path / "charts"
    paths = [charts.render(an, name, 15, out) for name in charts.CHARTS]
    assert [p.name for p in paths] == [f"{n}_top15.png" for n in charts.CHARTS]
    for p in paths:
        assert p.stat().st_size > 50_000
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_cli_and_empty_results(tmp_path):
    empty = tmp_path / "results"
    empty.mkdir()
    assert charts.main(["--results", str(empty), "--top-k", "5", "--chart", "all"]) == 0
    for name in charts.CHARTS:
        assert (tmp_path / "charts" / f"{name}_top5.png").is_file()


@pytest.mark.parametrize("sampling", ["greedy", "card"])
def test_cli_footer_identifies_the_measured_sampling_protocol(tmp_path, monkeypatch, sampling):
    from sweep.tests.test_frontier_confirmation import fixtures

    fixtures(tmp_path, proof_kind="eval")
    rendered = []

    def inspect_figure(fig, out_dir, chart, k):
        rendered.extend(text.get_text() for text in fig.texts)
        charts.plt.close(fig)
        return out_dir / f"{chart}_top{k}.png"

    monkeypatch.setattr(charts, "_save", inspect_figure)
    assert charts.main(["--results", str(tmp_path), "--chart", "latency", "--sampling", sampling]) == 0
    footer = next(text for text in rendered if text.startswith("Eval set:"))
    if sampling == "card":
        assert "model-card sampling" in footer
        assert "seeds averaged per question" in footer
        assert "temperature 0" not in footer
    else:
        assert "temperature 0" in footer


def test_capacity_description_reports_measured_passing_load(analysis, tmp_path, monkeypatch):
    _, an = analysis
    rendered = []

    def inspect_figure(fig, out_dir, chart, k):
        rendered.extend(text.get_text() for text in fig.texts)
        charts.plt.close(fig)
        return out_dir / f"{chart}_top{k}.png"

    monkeypatch.setattr(charts, "_save", inspect_figure)
    charts.render(an, "capacity", 15, tmp_path)
    subtitle = next(text for text in rendered if "Top 15" in text)
    assert "measured passing load" in subtitle
    assert "before it breaks" not in subtitle
