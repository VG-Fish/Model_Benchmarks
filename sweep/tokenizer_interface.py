"""Preserve a published ByteLevel tokenizer when its legacy class selects a wrong decoder.

The pinned Transformers version maps DeepSeek's legacy LlamaTokenizerFast declaration
to a SentencePiece-style backend. This isolated interface changes only that declaration;
vocabulary, token IDs, special tokens, chat template and immutable weights are preserved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

ASSETS = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
          "added_tokens.json", "chat_template.jinja", "vocab.json", "merges.txt", "tokenizer.model")
RECEIPT = "interface_receipt.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_interface(source: Path, output: Path) -> dict:
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("tokenizer interface must be separate from the immutable source")
    try:
        original = (source / "tokenizer_config.json").read_bytes()
        config = json.loads(original)
        tokenizer = json.loads((source / "tokenizer.json").read_bytes())
    except (OSError, ValueError) as exc:
        raise ValueError(f"incomplete source tokenizer: {exc}") from exc
    if config.get("tokenizer_class") not in {"LlamaTokenizer", "LlamaTokenizerFast"}:
        raise ValueError("this compatibility interface requires a legacy Llama tokenizer declaration")
    if tokenizer.get("decoder", {}).get("type") != "ByteLevel" or tokenizer.get("model", {}).get("type") != "BPE":
        raise ValueError("this compatibility interface requires a published ByteLevel BPE tokenizer")
    rewritten = (json.dumps({**config, "tokenizer_class": "TokenizersBackend"}, indent=2,
                            ensure_ascii=False) + "\n").encode()
    assets = {name: (source / name).read_bytes() for name in ASSETS
              if name != "tokenizer_config.json" and (source / name).is_file()}
    receipt = {"schema_version": 1, "source_path": str(source),
               "original_tokenizer_class": config["tokenizer_class"],
               "interface_tokenizer_class": "TokenizersBackend",
               "original_tokenizer_config_sha256": sha256(original),
               "interface_tokenizer_config_sha256": sha256(rewritten),
               "assets_sha256": {name: sha256(data) for name, data in assets.items()},
               "weights_modified": False,
               "reason": "Preserve the published ByteLevel BPE backend in pinned Transformers 5.17."}
    if output.exists():
        try:
            saved = json.loads((output / RECEIPT).read_text())
        except (OSError, ValueError) as exc:
            raise ValueError("existing output is not an owned tokenizer interface") from exc
        if (saved != receipt or (output / "tokenizer_config.json").read_bytes() != rewritten
                or any(not (output / name).is_file() or (output / name).read_bytes() != data
                       for name, data in assets.items())):
            raise ValueError("existing tokenizer interface mismatch")
        return saved
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + ".", dir=output.parent))
    try:
        (temporary / "tokenizer_config.json").write_bytes(rewritten)
        for name, data in assets.items():
            (temporary / name).write_bytes(data)
        (temporary / RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return receipt


def verify_interface(source: Path, output: Path) -> dict:
    """CPU-only check against the publisher's tokenizer.json loaded without the legacy class."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    reference = PreTrainedTokenizerFast.from_pretrained(source, local_files_only=True)
    actual = AutoTokenizer.from_pretrained(output, local_files_only=True)
    samples = ["Final answer: 100 μs. A 3.3 kΩ resistor.\n", "Final answer: B", "x = 0.0001 s\n"]
    checks = []
    for text in samples:
        expected = reference.encode(text, add_special_tokens=False)
        encoded = actual.encode(text, add_special_tokens=False)
        decoded = actual.decode(encoded, skip_special_tokens=False)
        if encoded != expected or decoded != text:
            raise ValueError("tokenizer interface failed published-token-ID or text round-trip verification")
        checks.append({"text": text, "token_ids": encoded, "decoded": decoded})
    messages = [{"role": "system", "content": "Check the student's calculation."},
                {"role": "user", "content": samples[0]}]
    if actual.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) != reference.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True):
        raise ValueError("tokenizer interface changed the publisher chat template")
    report = {"verified": True, "actual_class": type(actual).__name__,
              "backend_decoder": str(actual.backend_tokenizer.decoder),
              "checks": checks, "chat_template_unchanged": True}
    (Path(output) / "verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = {"receipt": build_interface(args.source, args.output)}
    if args.verify:
        result["verification"] = verify_interface(args.source, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
