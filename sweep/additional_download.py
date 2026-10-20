"""Download immutable model snapshots on the Rowdy login node, never in a GPU job."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import re


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def selected_files(artifact, siblings):
    allow = artifact.get("allow_patterns") or ["*"]
    ignore = artifact.get("ignore_patterns") or []
    return {s.rfilename: s.size for s in siblings
            if any(fnmatchcase(s.rfilename, p) for p in allow)
            and not any(fnmatchcase(s.rfilename, p) for p in ignore)}


def verify_snapshot(snapshot, selected):
    snapshot = Path(snapshot)
    if not any((snapshot / name).is_file() for name in ("config.json", "params.json")):
        raise ValueError("missing config.json or native Mistral params.json")
    if not any(snapshot.glob("*.safetensors")):
        raise ValueError("missing safetensors weights")
    for name, size in selected.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"unsafe snapshot file: {name}")
        path = snapshot / name
        if not path.is_file():
            raise ValueError(f"missing selected file: {name}")
        if size is not None and path.stat().st_size != size:
            raise ValueError(f"size mismatch: {name}")
    for index in snapshot.glob("*.safetensors.index.json"):
        weights = json.loads(index.read_text()).get("weight_map")
        if not isinstance(weights, dict) or not weights:
            raise ValueError(f"invalid shard index: {index.name}")
        for shard in set(weights.values()):
            if (not isinstance(shard, str) or Path(shard).is_absolute()
                    or ".." in Path(shard).parts or not (snapshot / shard).is_file()):
                raise ValueError(f"missing or unsafe shard in {index.name}")


def download_one(artifact, checkpoint_root, *, api, snapshot_download):
    key, repo, revision = (artifact[k] for k in ("key", "repo_id", "revision"))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", key):
        raise ValueError("unsafe artifact key")
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("revision must be a full immutable 40-character commit")
    root = Path(checkpoint_root)
    alias = root / key
    if alias.exists() and not alias.is_symlink():
        raise ValueError(f"existing checkpoint is not a managed symlink: {alias}")
    receipt_path = root / "downloads" / f"{key}.json"
    receipt = {"key": key, "repo_id": repo, "revision": revision, "complete": False,
               "status": "downloading", "started_utc": datetime.now(timezone.utc).isoformat()}
    save_json(receipt_path, receipt)
    try:
        info = api.model_info(repo, revision=revision, files_metadata=True)
        if info.sha != revision:
            raise ValueError("publisher resolved a different revision")
        selected = selected_files(artifact, info.siblings)
        if not selected or not any(n.endswith(".safetensors") for n in selected):
            raise ValueError("download selection contains no weights")
        receipt.update(selected_files=selected,
                       selected_bytes=sum(n or 0 for n in selected.values()))
        save_json(receipt_path, receipt)
        snapshot = Path(snapshot_download(repo_id=repo, revision=revision,
                         allow_patterns=artifact.get("allow_patterns"),
                         ignore_patterns=artifact.get("ignore_patterns"), max_workers=4)).resolve()
        if snapshot.name != revision:
            raise ValueError("snapshot directory does not match pinned revision")
        verify_snapshot(snapshot, selected)
        if alias.is_symlink() and alias.resolve() != snapshot:
            raise ValueError(f"existing checkpoint points at a different snapshot: {alias}")
        if not alias.is_symlink():
            alias.symlink_to(snapshot, target_is_directory=True)
        receipt.update(snapshot_path=str(snapshot), complete=True, status="complete",
                       finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        receipt.update(status="failed", error_type=type(error).__name__, error=str(error)[:1800],
                       finished_utc=datetime.now(timezone.utc).isoformat())
        save_json(receipt_path, receipt)
        raise
    save_json(receipt_path, receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--keys", nargs="+")
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args(argv)
    artifacts = json.loads(args.manifest.read_text())["artifacts"]
    if args.keys:
        missing = set(args.keys) - {a["key"] for a in artifacts}
        if missing:
            parser.error(f"unknown keys: {sorted(missing)}")
        artifacts = [a for a in artifacts if a["key"] in args.keys]
    from huggingface_hub import HfApi, snapshot_download
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, artifact, args.checkpoint_root,
                               api=HfApi(), snapshot_download=snapshot_download): artifact["key"]
                   for artifact in artifacts}
        for future in as_completed(futures):
            key = futures[future]
            try:
                receipt = future.result()
                print(json.dumps({"key": key, "status": receipt["status"],
                                  "selected_bytes": receipt["selected_bytes"]}), flush=True)
            except Exception as error:
                failed.append(key)
                print(json.dumps({"key": key, "status": "failed",
                                  "error_type": type(error).__name__}), flush=True)
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
