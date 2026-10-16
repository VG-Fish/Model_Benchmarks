"""Print concrete build/eval commands for isolated Ornith-9B ablations or measured max choices.

This planner never starts servers or submits GPU jobs. Each command is an argument array;
the preference server stage stays running until collection finishes. QAD and any MTP
refresh remain conditional on the installed architecture support and depth-1 gate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sweep.registry import MODELS
from sweep.serve import FIXED_FLAGS


def checkpoint_plan(option, *, fmt, kept=(), ckpt_root, adapter_root, data_root, items,
                    eval_files, calib=None, url="http://127.0.0.1:8000/v1"):
    if option not in ("core", "distil", "lora64", "pref", "qad", "max"):
        raise ValueError("unknown checkpoint option")
    if fmt not in ("bf16", "nvfp4"):
        raise ValueError("format must be bf16 or nvfp4")
    kept = set(kept)
    if kept - {"distil", "lora64", "pref", "qad"} or (kept and option != "max"):
        raise ValueError("--keep accepts measured distil/lora64/pref/qad improvements for max only")
    if option == "max" and not kept:
        raise ValueError("max requires at least one measured --keep option")
    flags = kept if option == "max" else {option}
    if "qad" in flags and fmt != "nvfp4":
        raise ValueError("QAD is only available with NVFP4")
    if not eval_files:
        raise ValueError("held-out eval files are required")
    if fmt == "nvfp4" and not calib:
        raise ValueError("NVFP4 needs a calibration file")
    ckpt_root, adapter_root, data_root = map(Path, (ckpt_root, adapter_root, data_root))
    tag = "qlora" if option == "core" else option
    final_key = f"ornith9b-{fmt}-{tag}"
    bf16_key = f"ornith9b-bf16-{tag}"
    bf16 = ckpt_root / bf16_key
    base = MODELS["ornith9b"].hf_id
    self_data = data_root / "self_ornith9b.jsonl"
    data = data_root / "teacher_swift27b.jsonl" if "distil" in flags else self_data
    stage_name = f"ornith9b-{tag}"
    stages = []

    def add(name, command=None, **extra):
        stage = {"name": name, **extra}
        if command is not None:
            stage["command"] = [str(arg) for arg in command]
        stages.append(stage)

    def merge(name, source, adapter, dest, key):
        add(name, ["./ctr", "python", "quant_qlora/serving/merge_adapter.py", "--base", source,
                   "--adapter", adapter, "--out", dest, "--key", key])

    def shared_data():
        return ["--items", items, *[value for path in eval_files for value in ("--eval", path)]]

    if option in ("pref", "qad"):
        bf16 = ckpt_root / "ornith9b-bf16-qlora"
        base = str(bf16)
    else:
        rank = 64 if "lora64" in flags else 16
        adapter = adapter_root / stage_name
        add("sft", ["./ctr", "python", "quant_qlora/qlora/train_qlora.py", "--model", base,
                    "--train", data, "--out", adapter, "--base-mode", "bf16" if rank == 64 else "nf4",
                    "--rank", rank, "--alpha", 2 * rank, "--lr", "1e-4", "--epochs", "2",
                    "--batch-size", "8", "--max-seq-len", "8192", "--overlong", "drop"],
            requires=[str(data)], note="Data must come from traces select, after eval separation checks.")
        merge_key = bf16_key + "-sft" if "pref" in flags else bf16_key
        bf16 = ckpt_root / merge_key
        merge("merge-sft", base, adapter / "adapter", bf16, merge_key)

    if "pref" in flags:
        served = bf16.name
        samples = data_root / f"{stage_name}_preference_samples.jsonl"
        pairs = data_root / f"{stage_name}_preference_pairs.jsonl"
        # The max policy is sampled after its own SFT, not from the core ablation policy.
        add("preference-server", ["./ctr", "vllm", "serve", bf16, "--served-model-name", served,
                                  "--host", "127.0.0.1", "--port", "8000", *FIXED_FLAGS,
                                  "--reasoning-parser", "qwen3", "--gpu-memory-utilization", "0.75"],
            lifecycle="run on a GB10 node, wait for /health, stop after preference-samples; train after shutdown")
        add("preference-samples", ["python", "-m", "quant_qlora.qlora.traces", "collect", *shared_data(),
                                   "--model", "ornith9b", "--served-model", served, "--url", url,
                                   "--samples", "4", "--budgets", "results/budgets.json", "--out", samples])
        add("preference-pairs", ["python", "-m", "quant_qlora.qlora.preference", *shared_data(),
                                 "--samples", samples, "--out", pairs],
            note="For judge-only questions, add the same external --judge/--judge-url used for trace selection.")
        adapter = adapter_root / (stage_name + "-pref")
        add("dpo", ["./ctr", "python", "-m", "quant_qlora.qlora.train_dpo", *shared_data(),
                    "--model", bf16, "--pairs", pairs, "--out", adapter, "--max-seq-len", "8192"],
            requires=[str(pairs)], note="Run --preflight-data-only then --preflight before the GPU training.")
        merged_pref = ckpt_root / bf16_key
        merge("merge-pref", bf16, adapter / "adapter", merged_pref, bf16_key)
        bf16 = merged_pref

    if fmt == "nvfp4":
        ptq = ckpt_root.parent / "ptq" / f"{stage_name}.pth"
        if option == "qad":
            ptq = ckpt_root.parent / "ptq" / "ornith9b-qlora.pth"
        else:
            quant_key = final_key + "-ptq" if "qad" in flags else final_key
            add("quantize", ["python", "quant_qlora/nvfp4/quantize.py", "--src", bf16,
                             "--key", quant_key, "--calib", calib, "--out-root", ckpt_root,
                             "--save-ptq", ptq],
                environment="isolated ModelOpt venv", requires=[str(calib)])
        if "qad" in flags:
            add("qad", ["python", "quant_qlora/nvfp4/quantize.py", "--src", bf16,
                        "--key", final_key, "--calib", calib, "--out-root", ckpt_root,
                        "--restore-ptq", ptq, "--qad-data", data,
                        "--qad-eval-file", eval_files[0], "--qad-epochs", "1"],
                conditional=True, environment="isolated ModelOpt venv",
                requires=[str(ptq), str(ptq) + ".json"],
                note="Exact saved core/preceding PTQ state and matching source/recipe are required; "
                     "GPU architecture support, memory, export and bf16 comparison remain to be checked.")
        add("nvfp4-check", ["bash", "quant_qlora/nvfp4/check_ckpt.sh", ckpt_root / final_key, bf16], conditional=True,
            note="Follow quant_qlora/nvfp4/README.md: confirm FP4 kernel, then compare all 24 answers "
                 "against this exact bf16 source; QAD repeats these checks.")

    # Gate execution computes acceptance changes and refuses missing metrics or a >10-point drop.
    add("gate", ["python", "-m", "sweep.pipeline", "gate", "--ckpt", final_key,
                 "--ckpt", f"ornith9b-{fmt}-base", "--eval-file", eval_files[0]],
        note="Add --execute on Rowdy. Requires original pilot budgets; checks 30 questions at all four "
             "levels, including depth-1 MTP acceptance. A failed acceptance gate requires external "
             "MTP refresh and a rerun; see quant_qlora/mtp.")
    add("agreement", ["python", "-m", "sweep.pipeline", "agreement", "--ckpt", final_key,
                      "--eval-file", eval_files[0]], note="Add --execute only after gate passes.")
    add("eval", ["python", "-m", "sweep.pipeline", "eval", "--ckpt", final_key,
                 "--eval-file", eval_files[0]], note="Add --execute after agreement selects depths.")
    return {"key": final_key, "format": fmt, "option": option, "kept": sorted(kept),
            "stages": stages, "training_executed": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("option", choices=("core", "distil", "lora64", "pref", "qad", "max"))
    parser.add_argument("--format", required=True, choices=("bf16", "nvfp4"))
    parser.add_argument("--keep", action="append", default=[])
    parser.add_argument("--items", required=True)
    parser.add_argument("--eval", required=True, action="append")
    parser.add_argument("--calib")
    parser.add_argument("--ckpt-root", default="/scratch/rowdy/gopal21/gb10_sweep/ckpts")
    parser.add_argument("--adapter-root", default="/scratch/rowdy/gopal21/gb10_sweep/adapters")
    parser.add_argument("--data-root", default="/scratch/rowdy/gopal21/gb10_sweep/data")
    args = parser.parse_args(argv)
    try:
        result = checkpoint_plan(args.option, fmt=args.format, kept=args.keep,
                                 ckpt_root=args.ckpt_root, adapter_root=args.adapter_root,
                                 data_root=args.data_root, items=args.items, eval_files=args.eval,
                                 calib=args.calib)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
