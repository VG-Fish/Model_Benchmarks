"""Inspect real safetensors artifacts after the export repair/publication gate."""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import load_file, save_file

from quant_qlora.nvfp4.quantize import mtp_tensors, require_integrity, verify_and_fix


MTP = "mtp.layers.0.self_attn.q_proj.weight"
MAIN = "model.language_model.layers.0.mlp.up_proj.weight"


def export_fixture(tmp_path, *, exported_mtp=None, include_main=True):
    source, export = tmp_path / "source", tmp_path / "export"
    source.mkdir()
    export.mkdir()
    tensors = {MAIN: torch.eye(2, dtype=torch.bfloat16),
               MTP: torch.tensor([[0.0, -0.0], [2.0, 3.0]], dtype=torch.bfloat16)}
    save_file(tensors, source / "model.safetensors")
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        key: "model.safetensors" for key in tensors}}))
    (source / "config.json").write_text(json.dumps({"text_config": {
        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": True}}))
    exported = {MAIN: tensors[MAIN]} if include_main else {}
    if exported_mtp is not None:
        exported[MTP] = exported_mtp
    # A scale is a plausible extra exported tensor, and permits the missing-main case.
    exported[MAIN + "_scale"] = torch.tensor([1.0])
    save_file(exported, export / "model.safetensors")
    (export / "config.json").write_text(json.dumps({"text_config": {"mtp_num_hidden_layers": 0}}))
    (export / "hf_quant_config.json").write_text(json.dumps({"quantization": {
        "quant_algo": "NVFP4", "exclude_modules": ["lm_head"]}}))
    return source, export


def test_export_reinserts_missing_mtp_and_restores_serving_configuration(tmp_path):
    source, export = export_fixture(tmp_path)
    report = verify_and_fix(export, source, mtp_tensors(source), None)
    require_integrity(report)
    index = json.loads((export / "model.safetensors.index.json").read_text())["weight_map"]
    restored = load_file(export / index[MTP])[MTP]
    assert torch.equal(restored.view(torch.uint8), mtp_tensors(source)[MTP].view(torch.uint8))
    assert index[MAIN] == "model.safetensors"
    config = json.loads((export / "config.json").read_text())
    assert config["text_config"] == {"mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": True}
    assert "mtp*" in config["quantization_config"]["ignore"]
    assert json.loads((export / "hf_quant_config.json").read_text())["quantization"]["exclude_modules"] == ["lm_head", "mtp*"]


def test_changed_mtp_signed_zero_cannot_pass_bit_exact_publication_gate(tmp_path):
    # Float equality considers +0 and -0 equal; the plan requires unchanged tensor bytes.
    changed = torch.tensor([[0.0, 0.0], [2.0, 3.0]], dtype=torch.bfloat16)
    source, export = export_fixture(tmp_path, exported_mtp=changed)
    report = verify_and_fix(export, source, mtp_tensors(source), None)
    with pytest.raises(ValueError, match="MTP"):
        require_integrity(report)


def test_repaired_mtp_does_not_hide_a_dropped_non_mtp_weight(tmp_path):
    source, export = export_fixture(tmp_path, include_main=False)
    report = verify_and_fix(export, source, mtp_tensors(source), None)
    assert report["missing_source_tensors"] == [MAIN]
    with pytest.raises(ValueError, match="missing"):
        require_integrity(report)
