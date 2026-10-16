"""Phase 0, check 6: synthetic Ornith-9B checkpoints with TWO MTP layers, to test vLLM's multi-layer MTP loading.

Each variant is a directory of symlinks to the HF snapshot plus a new config.json, a new index and one extra
shard holding mtp.layers.1.* (built from mtp.layers.0.*):
  copy        layer 1 = exact copy of layer 0                      (does a 2-layer checkpoint load and run?)
  corrupt     layer 1 with o_proj and down_proj zeroed (identity)  (is layer 1 actually used at draft step 2?)
  copy_mm / corrupt_mm   same, plus top-level num_nextn_predict_layers=2, which is what
              SpeculativeConfig.use_multi_module_mtp() reads to pick MultiModuleMTPSpeculator
              (Qwen3.5 configs only carry mtp_num_hidden_layers).
If layer 1 is used, 'corrupt' collapses acceptance at draft position 1 (0-based) relative to 'copy'.
  HF_HUB_OFFLINE=1 ./ctr python phase0/make_mtp2.py   # login node, CPU only, ~1 GB written per variant
"""
import glob
import json
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file

OUT = "/scratch/rowdy/gopal21/gb10_sweep/phase0"
SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--ukisai--Swift-1.5-Ornith-9B/snapshots/*"))[0]


def main():
    idx = json.load(open(os.path.join(SNAP, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    l0 = sorted(k for k in wm if k.startswith("mtp.layers.0."))
    tensors = {}
    for shard in sorted({wm[k] for k in l0}):
        with safe_open(os.path.join(SNAP, shard), "pt") as f:
            for k in l0:
                if wm[k] == shard:
                    tensors[k] = f.get_tensor(k)
    cfg0 = json.load(open(os.path.join(SNAP, "config.json")))
    for variant in ("copy", "corrupt", "copy_mm", "corrupt_mm"):
        d = os.path.join(OUT, f"ornith9b-mtp2-{variant}")
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(SNAP):
            if f in ("config.json", "model.safetensors.index.json"):
                continue
            dst = os.path.join(d, f)
            if not os.path.lexists(dst):
                os.symlink(os.path.realpath(os.path.join(SNAP, f)), dst)
        new = {}
        for k, t in tensors.items():
            t1 = t.clone()
            if variant.startswith("corrupt") and (k.endswith("self_attn.o_proj.weight") or k.endswith("mlp.down_proj.weight")):
                t1.zero_()
            new[k.replace("mtp.layers.0.", "mtp.layers.1.")] = t1.contiguous()
        save_file(new, os.path.join(d, "model-mtp-layer1.safetensors"), metadata={"format": "pt"})
        idx2 = {"metadata": dict(idx.get("metadata", {})), "weight_map": dict(wm)}
        for k in new:
            idx2["weight_map"][k] = "model-mtp-layer1.safetensors"
        json.dump(idx2, open(os.path.join(d, "model.safetensors.index.json"), "w"), indent=1)
        cfg = json.loads(json.dumps(cfg0))
        cfg.get("text_config", cfg)["mtp_num_hidden_layers"] = 2
        if variant.endswith("_mm"):
            cfg["num_nextn_predict_layers"] = 2
            cfg.get("text_config", cfg)["num_nextn_predict_layers"] = 2
        json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)
        json.dump({"key": f"ornith9b-mtp2-{variant}", "model": "ornith9b", "source": SNAP,
                   "notes": __doc__.split("\n")[0], "mtp_layers": 2, "variant": variant},
                  open(os.path.join(d, "phase0_meta.json"), "w"), indent=1)
        print(variant, d, len(new), "tensors,", sum(t.numel() for t in new.values()) * 2 / 2**20, "MiB")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
