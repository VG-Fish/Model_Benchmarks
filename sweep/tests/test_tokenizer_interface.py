"""Byte-level tokenizer compatibility must preserve vocabulary and immutable publisher assets."""
import hashlib
import importlib
import importlib.util
import json

import pytest


def module():
    assert importlib.util.find_spec("sweep.tokenizer_interface") is not None, "tokenizer interface builder is missing"
    return importlib.import_module("sweep.tokenizer_interface")


@pytest.fixture
def publisher(tmp_path):
    source = tmp_path / "publisher"
    source.mkdir()
    (source / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "LlamaTokenizerFast",
        "bos_token": "<start>", "eos_token": "<end>", "legacy": True,
        "chat_template": "{{ messages[0]['content'] }}", "clean_up_tokenization_spaces": False}))
    (source / "tokenizer.json").write_text(json.dumps({"decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": {"a": 0, "Ġa": 1}, "merges": []}}))
    (source / "model.safetensors").write_bytes(b"weights-are-not-tokenizer-assets")
    (source / "config.json").write_text('{"model_type":"qwen3"}')
    return source


def test_builder_changes_only_declared_tokenizer_class_and_records_both_hashes(publisher, tmp_path):
    # Catches rewriting vocabulary/token IDs, dropping chat controls, or mutating the original cache.
    before = {path.name: path.read_bytes() for path in publisher.iterdir()}
    output = tmp_path / "interface"
    receipt = module().build_interface(publisher, output)
    original = json.loads(before["tokenizer_config.json"])
    configured = json.loads((output / "tokenizer_config.json").read_text())
    assert configured == {**original, "tokenizer_class": "TokenizersBackend"}
    assert (output / "tokenizer.json").read_bytes() == before["tokenizer.json"]
    assert {path.name: path.read_bytes() for path in publisher.iterdir()} == before
    assert not (output / "model.safetensors").exists() and not (output / "config.json").exists()
    assert receipt["original_tokenizer_config_sha256"] == hashlib.sha256(before["tokenizer_config.json"]).hexdigest()
    assert receipt["interface_tokenizer_config_sha256"] == hashlib.sha256((output / "tokenizer_config.json").read_bytes()).hexdigest()
    assert receipt["assets_sha256"]["tokenizer.json"] == hashlib.sha256(before["tokenizer.json"]).hexdigest()


def test_existing_interface_is_verified_before_reuse(publisher, tmp_path):
    # Catches trusting a stale or edited tokenizer interface because its receipt still exists.
    output = tmp_path / "interface"
    first = module().build_interface(publisher, output)
    assert module().build_interface(publisher, output) == first
    (output / "tokenizer.json").write_text('{}')
    with pytest.raises(ValueError, match="mismatch"):
        module().build_interface(publisher, output)


@pytest.mark.parametrize("edit", ["decoder", "class", "missing"])
def test_builder_refuses_unrelated_or_incomplete_tokenizers(publisher, tmp_path, edit):
    # Catches applying the narrow DeepSeek compatibility workaround to arbitrary tokenizer families.
    if edit == "decoder":
        data = json.loads((publisher / "tokenizer.json").read_text())
        data["decoder"] = {"type": "Metaspace"}
        (publisher / "tokenizer.json").write_text(json.dumps(data))
    elif edit == "class":
        data = json.loads((publisher / "tokenizer_config.json").read_text())
        data["tokenizer_class"] = "GemmaTokenizer"
        (publisher / "tokenizer_config.json").write_text(json.dumps(data))
    else:
        (publisher / "tokenizer.json").unlink()
    with pytest.raises(ValueError):
        module().build_interface(publisher, tmp_path / "interface")


def test_existing_unowned_output_is_never_overwritten(publisher, tmp_path):
    # Catches replacing another experiment's tokenizer files when the destination path is wrong.
    output = tmp_path / "interface"
    output.mkdir()
    (output / "keep.txt").write_text("owned by another task")
    with pytest.raises(ValueError, match="existing"):
        module().build_interface(publisher, output)
    assert (output / "keep.txt").read_text() == "owned by another task"
