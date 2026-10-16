"""Models, checkpoints, config ids and server launch groups for the GB10 sweep.

Base models are listed here; every other checkpoint is discovered from
/scratch/rowdy/gopal21/gb10_sweep/ckpts/<ckpt_key>/sweep_meta.json (override the root with
SWEEP_CKPT_ROOT). Names follow sweep/CONTRACTS.md:

  checkpoint key  <model>-<fmt>-<train>[-<suffix>]     e.g. ornith9b-nvfp4-qlora
  config id       <ckpt_key>.<level>.mtp<k>[.<option>]  e.g. swift27b-bf16-base.high.mtp2

  python -m sweep.registry list                  checkpoints (base + built), with presence
  python -m sweep.registry configs [--ckpt KEY]  the 144 core config ids (or one checkpoint's 16)
  python -m sweep.registry launches              core server launches (checkpoint x MTP depth)
  python -m sweep.registry resolve KEY           one checkpoint as JSON (path, model, parsers)
  python -m sweep.registry parse CONFIG_ID       config id parts as JSON
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

CKPT_ROOT = Path(os.environ.get("SWEEP_CKPT_ROOT", "/scratch/rowdy/gopal21/gb10_sweep/ckpts"))
HF_HUB = Path(os.environ.get("HF_HUB_CACHE")
              or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")

LEVELS = ("off", "low", "medium", "high")
MTP_DEPTHS = (0, 1, 2, 3)
OPTIONS = ("tools", "cap8k", "bo3")
FORMATS = ("bf16", "nvfp4")
TRAINS = ("base", "qlora", "distil", "lora64", "pref", "qad", "max")

# The model card's recommended sampling, used by `run_eval --sampling card` and best-of-3.
CARD_SAMPLING_SWIFT = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                       "presence_penalty": 0.0, "repetition_penalty": 1.0}


@dataclass(frozen=True)
class Model:
    name: str
    hf_id: str
    mechanism: str               # reasoning mechanism for low/medium/high: "effort" | "budget"
    reasoning_parser: str = "qwen3"
    # vLLM tool-calling flags for the `tools` option; keep in step with sweep/tools/README.md.
    tool_flags: tuple = ("--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder")
    mtp_layers: int = 1
    moe: bool = False
    base_fmt: str = "bf16"       # format of the HF weights
    in_core_grid: bool = True    # False: reference model, base checkpoint only (no QLoRA, no bf16)
    card_sampling: dict = field(default_factory=lambda: dict(CARD_SAMPLING_SWIFT))
    notes: str = ""


MODELS: dict[str, Model] = {
    "ornith9b": Model(
        "ornith9b", "ukisai/Swift-1.5-Ornith-9B", "budget",
        # template emits Qwen3-Coder XML tool calls (tools agent); the card's command says qwen3_xml
        notes="card: T 1.0, top_p 0.95, top_k 20, min_p 0"),
    "swift27b": Model(
        "swift27b", "ukisai/Swift-1.5-Qwen3.8-27b", "effort",
        notes="chat template reasoning_effort xhigh (default) | medium | low"),
    "q36a3b": Model(
        "q36a3b", "nvidia/Qwen3.6-35B-A3B-NVFP4", "budget",
        moe=True, base_fmt="nvfp4", in_core_grid=False,
        # Qwen3.6 thinking-mode recommendation; not yet checked against the NVIDIA card.
        card_sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                       "presence_penalty": 0.0, "repetition_penalty": 1.0},
        notes="reference model; card sampling unverified"),
}

KEY_RE = re.compile(r"^(?P<model>[a-z0-9]+)-(?P<fmt>bf16|nvfp4)-(?P<train>[a-z0-9]+)(?:-(?P<suffix>[a-z0-9-]+))?$")
CID_RE = re.compile(r"^(?P<ckpt>[a-z0-9-]+)\.(?P<level>off|low|medium|high)\.mtp(?P<k>\d)(?:\.(?P<option>[a-z0-9]+))?$")


@dataclass
class Checkpoint:
    key: str
    model: str
    fmt: str
    train: str
    path: str            # local directory, or the HF id for base checkpoints
    source: str          # "hf" (base, listed here) | "built" (discovered under CKPT_ROOT)
    exists: bool
    suffix: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def info(self) -> Model:
        return MODELS[self.model]

    def to_dict(self) -> dict:
        d = asdict(self)
        m = self.info
        d.update(hf_id=m.hf_id, mechanism=m.mechanism, reasoning_parser=m.reasoning_parser,
                 tool_flags=list(m.tool_flags), moe=m.moe)
        return d


def parse_ckpt_key(key: str) -> dict:
    m = KEY_RE.match(key)
    if not m or m["model"] not in MODELS:
        raise ValueError(f"bad checkpoint key {key!r}: want <model>-<fmt>-<train>[-suffix], "
                         f"model in {sorted(MODELS)}")
    if m["train"] not in TRAINS:
        raise ValueError(f"bad checkpoint key {key!r}: train {m['train']!r} not in {TRAINS}")
    return {"model": m["model"], "fmt": m["fmt"], "train": m["train"], "suffix": m["suffix"] or ""}


def config_id(ckpt_key: str, level: str, k: int, option: str | None = None) -> str:
    parse_ckpt_key(ckpt_key)
    if level not in LEVELS:
        raise ValueError(f"level {level!r} not in {LEVELS}")
    if int(k) not in MTP_DEPTHS:
        raise ValueError(f"MTP depth {k!r} not in {MTP_DEPTHS}")
    if option and option not in OPTIONS:
        raise ValueError(f"option {option!r} not in {OPTIONS}")
    return f"{ckpt_key}.{level}.mtp{int(k)}" + (f".{option}" if option else "")


def parse_config_id(cid: str) -> dict:
    m = CID_RE.match(cid)
    if not m:
        raise ValueError(f"bad config id {cid!r}: want <ckpt_key>.<level>.mtp<k>[.<option>]")
    k, option = int(m["k"]), m["option"]
    if k not in MTP_DEPTHS or (option and option not in OPTIONS):
        raise ValueError(f"bad config id {cid!r}")
    return {"config_id": cid, "ckpt_key": m["ckpt"], **parse_ckpt_key(m["ckpt"]),
            "level": m["level"], "k": k, "option": option}


def _hf_cached(hf_id: str) -> bool:
    return (HF_HUB / ("models--" + hf_id.replace("/", "--")) / "snapshots").is_dir()


def base_checkpoints() -> dict[str, Checkpoint]:
    out = {}
    for name, m in MODELS.items():
        key = f"{name}-{m.base_fmt}-base"
        out[key] = Checkpoint(key, name, m.base_fmt, "base", m.hf_id, "hf", _hf_cached(m.hf_id))
    return out


def discover(root: Path | str | None = None) -> dict[str, Checkpoint]:
    """Built checkpoints: every <root>/<key>/sweep_meta.json whose key parses."""
    root = Path(root) if root is not None else CKPT_ROOT
    out: dict[str, Checkpoint] = {}
    if not root.is_dir():
        return out
    for meta_p in sorted(root.glob("*/sweep_meta.json")):
        d = meta_p.parent
        try:
            meta = json.loads(meta_p.read_text())
        except (OSError, json.JSONDecodeError) as e:
            print(f"[registry] skipping {meta_p}: {e}", file=sys.stderr)
            continue
        key = meta.get("key") or d.name
        if key != d.name:
            print(f"[registry] {meta_p}: key {key!r} differs from directory name; using {d.name!r}",
                  file=sys.stderr)
            key = d.name
        try:
            parts = parse_ckpt_key(key)
        except ValueError as e:
            print(f"[registry] skipping {d}: {e}", file=sys.stderr)
            continue
        has_weights = any(d.glob("*.safetensors"))
        out[key] = Checkpoint(key, parts["model"], parts["fmt"], parts["train"], str(d), "built",
                              has_weights, parts["suffix"], meta)
    return out


def checkpoints(root: Path | str | None = None) -> dict[str, Checkpoint]:
    """Base checkpoints plus built ones; a built directory with a base key overrides the HF id."""
    return {**base_checkpoints(), **discover(root)}


def resolve(key: str, root: Path | str | None = None) -> Checkpoint:
    all_ = checkpoints(root)
    if key in all_:
        return all_[key]
    parts = parse_ckpt_key(key)
    d = Path(root) if root is not None else CKPT_ROOT
    return Checkpoint(key, parts["model"], parts["fmt"], parts["train"], str(d / key), "built",
                      False, parts["suffix"])


def core_checkpoint_keys() -> list[str]:
    """The 9 core checkpoints: 2 models x 2 formats x {base, qlora}, plus the reference model."""
    keys = []
    for name, m in MODELS.items():
        if m.in_core_grid:
            keys += [f"{name}-{fmt}-{train}" for fmt in FORMATS for train in ("base", "qlora")]
        else:
            keys.append(f"{name}-{m.base_fmt}-base")
    return keys


def launch_groups(keys: list[str] | None = None) -> list[tuple[str, int]]:
    """One vLLM launch per (checkpoint, MTP depth); the reasoning level is per request."""
    return [(key, k) for key in (keys or core_checkpoint_keys()) for k in MTP_DEPTHS]


def core_configs(keys: list[str] | None = None) -> list[str]:
    return [config_id(key, level, k) for key, k in launch_groups(keys) for level in LEVELS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="checkpoints, base and built")
    p = sub.add_parser("configs", help="core config ids")
    p.add_argument("--ckpt", action="append", help="limit to these checkpoint keys")
    sub.add_parser("launches", help="core server launches")
    p = sub.add_parser("resolve", help="one checkpoint as JSON")
    p.add_argument("key")
    p = sub.add_parser("parse", help="config id parts as JSON")
    p.add_argument("config_id")
    a = ap.parse_args()

    if a.cmd == "list":
        ck = checkpoints()
        core = set(core_checkpoint_keys())
        print(f"{'key':34} {'model':9} {'fmt':6} {'train':7} {'src':5} {'ok':3} {'core':4} path")
        for key in sorted(set(ck) | core):
            c = ck.get(key) or resolve(key)
            print(f"{key:34} {c.model:9} {c.fmt:6} {c.train:7} {c.source:5} "
                  f"{'yes' if c.exists else 'no':3} {'yes' if key in core else '':4} {c.path}")
        print(f"\nbuilt checkpoints are discovered under {CKPT_ROOT}; HF cache {HF_HUB}")
    elif a.cmd == "configs":
        ids = core_configs(a.ckpt)
        print("\n".join(ids))
        print(f"# {len(ids)} configs", flush=True)
    elif a.cmd == "launches":
        groups = launch_groups()
        ck = checkpoints()
        for key, k in groups:
            print(f"{key} mtp{k}{'' if key in ck and ck[key].exists else '   (checkpoint missing)'}")
        print(f"# {len(groups)} launches")
    elif a.cmd == "resolve":
        print(json.dumps(resolve(a.key).to_dict(), indent=1))
    elif a.cmd == "parse":
        print(json.dumps(parse_config_id(a.config_id), indent=1))


if __name__ == "__main__":
    main()
