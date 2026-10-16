"""Phase 0, check 1: summarize a ModelOpt checkpoint's quantization config.

Groups hf_quant_config.json's per-layer algorithms by module pattern (layer index -> N), lists the
exclude_modules, and reports which tensor names in the safetensors index are left unquantized
(no weight_scale), so the nvfp4 agent can match the recipe.
  ./ctr python phase0/quant_summary.py <snapshot dir> [--json out.json]
"""
import argparse
import collections
import json
import os
import re


def pat(name):
    return re.sub(r"\.\d+\.", ".N.", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snap")
    ap.add_argument("--json")
    a = ap.parse_args()
    q = json.load(open(os.path.join(a.snap, "hf_quant_config.json")))
    cfg = json.load(open(os.path.join(a.snap, "config.json")))
    qc = dict(cfg.get("quantization_config") or {})
    for g in (qc.get("config_groups") or {}).values():   # targets are per-layer lists; keep patterns
        if isinstance(g.get("targets"), list):
            g["targets"] = dict(collections.Counter(pat(t + ".") .rstrip(".") for t in g["targets"]))
    out = {"producer": q.get("producer"), "quant_algo": q["quantization"].get("quant_algo"),
           "kv_cache_quant_algo": q["quantization"].get("kv_cache_quant_algo"),
           "group_size": q["quantization"].get("group_size"),
           "exclude_modules": q["quantization"].get("exclude_modules"),
           "config_quantization_config": {k: v for k, v in qc.items() if k not in ("quantized_layers", "ignore")},
           "config_ignore": (cfg.get("quantization_config") or {}).get("ignore")}
    groups = collections.defaultdict(collections.Counter)
    for name, spec in (q["quantization"].get("quantized_layers") or {}).items():
        groups[pat(name)][spec.get("quant_algo") + (f"/g{spec['group_size']}" if spec.get("group_size") else "")] += 1
    out["quantized_layers_by_pattern"] = {k: dict(v) for k, v in sorted(groups.items())}
    idx = json.load(open(os.path.join(a.snap, "model.safetensors.index.json")))["weight_map"]
    names = set(idx)
    quantized_mods = {n[: -len(".weight_scale")] for n in names if n.endswith(".weight_scale")}
    unq = collections.Counter()
    for n in names:
        if n.endswith(".weight") and n[: -len(".weight")] not in quantized_mods:
            unq[pat(n)] += 1
    out["unquantized_weights_by_pattern"] = dict(sorted(unq.items()))
    out["mtp_tensors"] = sum(1 for n in names if n.startswith("mtp.") or ".mtp." in n)
    out["mtp_quantized"] = sorted({pat(m) for m in quantized_mods if m.startswith("mtp") or ".mtp." in m})
    tc = cfg.get("text_config", cfg)
    out["mtp_num_hidden_layers"] = tc.get("mtp_num_hidden_layers")
    out["architectures"] = cfg.get("architectures")
    s = json.dumps(out, indent=1)
    if not a.json:
        print(s)
    if a.json:
        open(a.json, "w").write(s)


if __name__ == "__main__":
    main()
