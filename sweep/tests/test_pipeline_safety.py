"""A saved training gate must explicitly certify every required measurement."""
import json

import pytest

from sweep import pipeline


KEY = "ornith9b-bf16-qlora"


def write_gate(tmp_path, **changes):
    gate = {
        "ckpt_key": KEY,
        "pass": True,
        "mtp_refresh_required": False,
        "rows": [
            {"level": level, "passed": True, "n": 30}
            for level in ("off", "low", "medium", "high")
        ],
    }
    gate.update(changes)
    (tmp_path / f"{KEY}.json").write_text(json.dumps(gate))
    return gate


@pytest.mark.parametrize("refresh", [None, "false", 0])
def test_unknown_or_nonboolean_refresh_status_blocks_checkpoint(tmp_path, refresh):
    write_gate(tmp_path, mtp_refresh_required=refresh)
    with pytest.raises(ValueError, match="gate"):
        pipeline.require_gate(KEY, tmp_path)


def test_absent_refresh_measurement_blocks_checkpoint(tmp_path):
    gate = write_gate(tmp_path)
    del gate["mtp_refresh_required"]
    (tmp_path / f"{KEY}.json").write_text(json.dumps(gate))
    with pytest.raises(ValueError, match="gate"):
        pipeline.require_gate(KEY, tmp_path)


@pytest.mark.parametrize("count", [float("nan"), 30.5, True])
def test_invalid_question_counts_cannot_certify_thirty_question_gate(tmp_path, count):
    gate = write_gate(tmp_path)
    gate["rows"][2]["n"] = count
    write_gate(tmp_path, **gate)
    with pytest.raises(ValueError, match="gate"):
        pipeline.require_gate(KEY, tmp_path)


@pytest.mark.parametrize("field", ["pass", "passed"])
def test_string_false_cannot_certify_gate_success(tmp_path, field):
    gate = write_gate(tmp_path)
    if field == "pass":
        gate["pass"] = "false"
    else:
        gate["rows"][0]["passed"] = "false"
    write_gate(tmp_path, **gate)
    with pytest.raises(ValueError, match="gate"):
        pipeline.require_gate(KEY, tmp_path)


def test_gate_copied_from_another_checkpoint_is_rejected(tmp_path):
    write_gate(tmp_path, ckpt_key="swift27b-bf16-qlora")
    with pytest.raises(ValueError, match="gate"):
        pipeline.require_gate(KEY, tmp_path)


def test_duplicate_reasoning_level_cannot_count_as_independent_gate_evidence(tmp_path):
    gate = write_gate(tmp_path)
    gate["rows"].append(dict(gate["rows"][0]))
    write_gate(tmp_path, **gate)
    with pytest.raises(ValueError, match="gate"):
        pipeline.require_gate(KEY, tmp_path)
