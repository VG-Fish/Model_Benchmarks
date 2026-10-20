"""Protect checkpoint identity and prevent incomplete downloads entering GPU jobs."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


REV = "a" * 40


def artifact(**changes):
    return {"key": "sample-bf16", "repo_id": "publisher/model", "revision": REV,
            "allow_patterns": ["*.json", "*.safetensors"],
            "ignore_patterns": ["*/*"], **changes}


def write_snapshot(path):
    path.mkdir()
    (path / "config.json").write_text('{}')
    (path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"layer.weight": "model-00001-of-00001.safetensors"}}))
    (path / "model-00001-of-00001.safetensors").write_bytes(b"weights")


def test_selects_root_layout_without_duplicate_original_weights():
    from sweep.additional_download import selected_files
    siblings = [SimpleNamespace(rfilename=name, size=size) for name, size in [
        ("config.json", 2), ("model.safetensors", 7),
        ("original/model.safetensors", 99), ("metal/model.safetensors", 99)]]
    assert selected_files(artifact(), siblings) == {"config.json": 2, "model.safetensors": 7}


def test_rejects_floating_revision_before_network_or_writes(tmp_path):
    from sweep.additional_download import download_one
    with pytest.raises(ValueError, match="revision"):
        download_one(artifact(revision="main"), tmp_path, api=None, snapshot_download=None)
    assert list(tmp_path.iterdir()) == []


def test_missing_shard_cannot_produce_complete_receipt(tmp_path):
    from sweep.additional_download import verify_snapshot
    snapshot = tmp_path / REV
    write_snapshot(snapshot)
    (snapshot / "model-00001-of-00001.safetensors").unlink()
    with pytest.raises(ValueError, match="missing"):
        verify_snapshot(snapshot, {"config.json": 2,
                                  "model-00001-of-00001.safetensors": 7})


def test_partial_weight_size_cannot_be_marked_complete(tmp_path):
    from sweep.additional_download import verify_snapshot
    snapshot = tmp_path / REV
    write_snapshot(snapshot)
    with pytest.raises(ValueError, match="size"):
        verify_snapshot(snapshot, {"model-00001-of-00001.safetensors": 8})


def test_index_cannot_reference_unselected_or_escaping_shards(tmp_path):
    from sweep.additional_download import verify_snapshot
    snapshot = tmp_path / REV
    write_snapshot(snapshot)
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"layer.weight": "../outside.safetensors"}}))
    with pytest.raises(ValueError, match="shard"):
        verify_snapshot(snapshot, {"config.json": 2})


def test_complete_receipt_and_symlink_only_after_verification(tmp_path):
    from sweep.additional_download import download_one
    snapshot = tmp_path / REV
    write_snapshot(snapshot)
    files = {p.name: p.stat().st_size for p in snapshot.iterdir()}
    api = SimpleNamespace(model_info=lambda *a, **k: SimpleNamespace(
        sha=REV, siblings=[SimpleNamespace(rfilename=n, size=s) for n, s in files.items()]))
    seen = []

    def fetch(**kwargs):
        seen.append(kwargs)
        return str(snapshot)

    root = tmp_path / "checkpoints"
    receipt = download_one(artifact(), root, api=api, snapshot_download=fetch)
    assert seen[0]["revision"] == REV
    assert receipt["complete"] is True
    assert (root / "sample-bf16").resolve() == snapshot
    saved = json.loads((root / "downloads/sample-bf16.json").read_text())
    assert saved["revision"] == REV and saved["selected_bytes"] == sum(files.values())


def test_existing_different_checkpoint_is_never_overwritten(tmp_path):
    from sweep.additional_download import download_one
    root = tmp_path / "checkpoints"
    (root / "sample-bf16").mkdir(parents=True)
    (root / "sample-bf16/precious.txt").write_text("keep")
    with pytest.raises(ValueError, match="existing"):
        download_one(artifact(), root, api=None, snapshot_download=None)
    assert (root / "sample-bf16/precious.txt").read_text() == "keep"


def test_native_mistral_layout_accepts_params_instead_of_hf_config(tmp_path):
    from sweep.additional_download import verify_snapshot
    snapshot = tmp_path / REV
    snapshot.mkdir()
    (snapshot / "params.json").write_text('{}')
    (snapshot / "consolidated.safetensors").write_bytes(b"weights")
    verify_snapshot(snapshot, {"params.json": 2, "consolidated.safetensors": 7})
