"""Run the real DPO data preflight before any model packages are imported."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from quant_qlora.qlora.preference import build_pairs


ROOT = Path(__file__).resolve().parents[3]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def training_fixture(tmp_path):
    item = {"id": "course-1", "category": "course-context", "messages": [
        {"role": "system", "content": "Use only the retrieved manual."},
        {"role": "user", "content": "Manual: supply output is 5 V. What is its voltage?"}],
        "grading": {"type": "exact", "answers": ["5 V"]}}
    rows = []
    for level in ("off", "low", "medium", "high"):
        for answer in ("5 V", "6 V"):
            rows.append({"question_id": item["id"], "level": level, "answer_text": answer,
                         "reasoning_text": "Read the manual." if level != "off" else "",
                         "reasoning_tokens": 8 if level != "off" else 0, "answer_tokens": 3,
                         "finish_reason": "stop", "hit_budget": False, "hit_cap": False,
                         "chat_template_kwargs": {"enable_thinking": level != "off"},
                         "prompt_messages": item["messages"]})
    pairs, _ = build_pairs([item], rows, [])
    items, held, data = [tmp_path / name for name in ("items.jsonl", "held.jsonl", "pairs.jsonl")]
    write_jsonl(items, [item])
    write_jsonl(held, [{"id": "held-1", "category": "cmos", "messages": [{"role": "user", "content":
        "Explain why an open CMOS input drifts unpredictably."}],
        "grading": {"type": "exact", "answers": ["floating input"]}}])
    write_jsonl(data, pairs)
    return items, held, data, pairs


def preflight(tmp_path, items, held, data):
    return subprocess.run([sys.executable, "-m", "quant_qlora.qlora.train_dpo",
        "--items", str(items), "--eval", str(held), "--pairs", str(data),
        "--model", str(tmp_path / "offline-bf16-model"), "--out", str(tmp_path / "adapter"),
        "--lexical-only", "--preflight-data-only"], cwd=ROOT, capture_output=True, text=True)


def test_complete_audited_pairs_pass_real_cli_without_loading_a_model(tmp_path):
    items, held, data, _ = training_fixture(tmp_path)
    result = preflight(tmp_path, items, held, data)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["n_pairs"] == 4
    assert report["levels"] == {"off": 1, "low": 1, "medium": 1, "high": 1}
    assert not (tmp_path / "adapter").exists()


@pytest.mark.parametrize("side", ["chosen", "rejected"])
def test_dpo_cli_refuses_trace_generated_with_different_retrieved_context(tmp_path, side):
    # The answer and top-level prompt still match; stale trace provenance must block training.
    items, held, data, pairs = training_fixture(tmp_path)
    pairs[0][side + "_trace"]["prompt_messages"] = [
        {"role": "user", "content": "An earlier manual said the source output was 5 V."}]
    write_jsonl(data, pairs)
    result = preflight(tmp_path, items, held, data)
    assert result.returncode == 2, result.stdout
    assert "prompt" in result.stderr
    assert not (tmp_path / "adapter").exists()
