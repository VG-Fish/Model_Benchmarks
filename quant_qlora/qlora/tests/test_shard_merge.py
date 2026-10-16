"""Exercise the real merger on tiny safetensors, including preserved MTP bytes."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import load_file, save_file

SCRIPT = Path(__file__).resolve().parents[2] / "serving" / "merge_adapter.py"
WEIGHT = "model.language_model.layers.0.self_attn.q_proj.weight"
MTP = "mtp.layers.0.self_attn.q_proj.weight"
UNTOUCHED = "model.language_model.layers.0.self_attn.k_proj.weight"


def fixtures(tmp_path, target=WEIGHT, rank=1):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()
    save_file({WEIGHT: torch.ones(2, 2, dtype=torch.bfloat16),
               MTP: torch.tensor([[0.0, -0.0], [2.0, 3.0]], dtype=torch.bfloat16)}, base / "model-1.safetensors")
    save_file({UNTOUCHED: torch.arange(4).reshape(2, 2).to(torch.bfloat16)}, base / "model-2.safetensors")
    (base / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 24},
        "weight_map": {WEIGHT: "model-1.safetensors", MTP: "model-1.safetensors",
                       UNTOUCHED: "model-2.safetensors"}}))
    (base / "config.json").write_text(json.dumps({"text_config": {"mtp_num_hidden_layers": 1}}))
    (adapter / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": rank,
                                                            "lora_alpha": 2, "bias": "none"}))
    module = "base_model.model." + target.removesuffix(".weight")
    A = torch.tensor([[1.0, 2.0]]) if rank == 1 else torch.eye(2)
    B = torch.tensor([[1.0], [3.0]]) if rank == 1 else torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    save_file({module + ".lora_A.weight": A, module + ".lora_B.weight": B}, adapter / "adapter_model.safetensors")
    return base, adapter


@pytest.mark.parametrize("rank,expected", [(1, [[3.0, 5.0], [7.0, 13.0]]), (2, [[2.0, 3.0], [4.0, 5.0]])])
def test_shard_merge_applies_fp32_delta_and_copies_mtp_unchanged(tmp_path, rank, expected):
    base, adapter = fixtures(tmp_path, rank=rank)
    out = tmp_path / "ornith9b-bf16-qlora"
    result = subprocess.run([sys.executable, str(SCRIPT), "--base", str(base), "--adapter", str(adapter),
                             "--out", str(out)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    merged = load_file(out / "model-1.safetensors")[WEIGHT]
    assert merged.tolist() == expected
    assert torch.equal(load_file(out / "model-1.safetensors")[MTP].view(torch.uint8),
                       load_file(base / "model-1.safetensors")[MTP].view(torch.uint8))
    assert (out / "model-2.safetensors").read_bytes() == (base / "model-2.safetensors").read_bytes()
    assert json.loads((out / "merge_info.json").read_text())["n_mtp_tensors"] == 1
    assert json.loads((out / "model.safetensors.index.json").read_text()) == json.loads((base / "model.safetensors.index.json").read_text())


def test_merge_refuses_aliasing_source_and_mtp_adapter_targets(tmp_path):
    base, adapter = fixtures(tmp_path, target=MTP)
    before = (base / "model-1.safetensors").read_bytes()
    for out, extra, reason in [(base, ["--overwrite"], "source"), (tmp_path / "output", [], "MTP")]:
        result = subprocess.run([sys.executable, str(SCRIPT), "--base", str(base), "--adapter", str(adapter),
                                 "--out", str(out), *extra], capture_output=True, text=True)
        assert result.returncode != 0
        assert reason in result.stderr
        assert (base / "model-1.safetensors").read_bytes() == before
