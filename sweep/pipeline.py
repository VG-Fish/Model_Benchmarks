"""Plan or execute sweep stages; default is a reviewable JSON manifest, with no jobs submitted.

Run on Rowdy with --execute to submit each launch through submit.sh and wait for completion.
Stages: pilot -> gate -> agreement -> eval -> confirm. Build/quantize checkpoints before gate.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shlex
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from sweep.registry import LEVELS, MODELS, MTP_DEPTHS, core_checkpoint_keys, parse_ckpt_key, resolve


@dataclass(frozen=True)
class Launch:
    key: str
    k: int
    levels: tuple[str, ...]
    kind: str
    stress: bool = False
    option: str | None = None
    sampling: str = "greedy"
    seeds: int = 0


def plan_launches(stage: str, keys: list[str] | None = None, best: dict | None = None,
                  option: str | None = None) -> list[Launch]:
    keys = core_checkpoint_keys() if keys is None else keys
    if option and any(parse_ckpt_key(key)["model"] != "ornith9b" for key in keys):
        raise ValueError("serving options require Ornith-9B checkpoints")
    if stage == "pilot":
        return [Launch(key, 0, ("high",), "pilot") for key in keys
                if (parts := parse_ckpt_key(key))["train"] == "base" and not parts["suffix"]
                and parts["fmt"] == MODELS[parts["model"]].base_fmt
                and MODELS[parts["model"]].mechanism == "budget"]
    if stage == "gate":
        return [Launch(key, 1, LEVELS, "gate") for key in keys]
    if stage == "agreement":
        if option == "bo3":
            raise ValueError("best-of-3 uses sampling and has no exact-match agreement stage")
        return [Launch(key, k, LEVELS, "mtpcheck", True, option) for key in keys for k in MTP_DEPTHS]
    if stage == "eval":
        out = []
        for key in keys:
            selected: dict[int, list[str]] = {0: list(LEVELS)}
            if option != "bo3":
                group = (best or {}).get(key + (f".{option}" if option else ""), {})
                for level in LEVELS:
                    entry = group.get(level, {})
                    k = entry.get("best_k")
                    if k not in MTP_DEPTHS or not entry.get("depths", {}).get(str(k), {}).get("eligible"):
                        raise ValueError(f"{key} {level}: run the agreement stage and select a verified depth first")
                    if k:
                        selected.setdefault(k, []).append(level)
            out += [Launch(key, k, tuple(levels), "eval", True, option) for k, levels in sorted(selected.items())]
        return out
    raise ValueError(f"unknown stage {stage!r}")


def require_gate(key: str, gate_root: Path) -> None:
    if parse_ckpt_key(key)["train"] == "base":
        return
    path = gate_root / f"{key}.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    rows = data.get("rows", []) if isinstance(data, dict) else []
    valid_rows = (
        isinstance(rows, list) and len(rows) == len(LEVELS)
        and all(isinstance(r, dict) and r.get("passed") is True
                and type(r.get("n")) is int and r["n"] >= 30 for r in rows)
        and {r.get("level") for r in rows} == set(LEVELS)
    )
    if (not isinstance(data, dict) or data.get("pass") is not True or not valid_rows
            or data.get("ckpt_key", key) != key
            or data.get("mtp_refresh_required") is not False):
        raise ValueError(f"{key}: missing or failed four-level QLoRA/MTP gate at {path}")


def launch_command(launch: Launch, *, eval_file: str, results_root: str,
                   questions_per_student: int, latency_target: float) -> tuple[list[str], dict[str, str]]:
    command = ["bash", "sweep/submit.sh", "--wait", "--parsable", "-J",
               f"ev-{launch.key}-k{launch.k}", "sweep/launch.sbatch", launch.key, str(launch.k),
               launch.kind, ",".join(launch.levels), eval_file]
    env = {"STRESS": str(int(launch.stress)), "QUESTIONS_PER_STUDENT": str(questions_per_student),
           "LATENCY_TARGET": str(latency_target), "RESULTS_ROOT": results_root,
           "OPTION": launch.option or "", "SAMPLING": launch.sampling, "SEEDS": str(launch.seeds),
           "CONC": "8"}
    return command, env


def finalize_gates(keys: list[str], results_root: Path, gate_root: Path) -> None:
    from quant_qlora.qlora.gate import main as check_gate
    from quant_qlora.mtp.gate import compare_levels
    from sweep.mtp_check import latest_run

    gate_root.mkdir(parents=True, exist_ok=True)
    for key in keys:
        ck = resolve(key)
        if ck.train == "base":
            continue
        base_key = f"{ck.model}-{ck.fmt}-base"
        sides = []
        run_sides = []
        path = gate_root / f"{key}.json"
        path.write_text(json.dumps({"pass": False, "ckpt_key": key, "error": "gate evaluation pending"}))
        for side in (key, base_key):
            dirs = [latest_run(f"{side}.{level}.mtp1", kinds=("gate",), results_root=results_root)
                    for level in LEVELS]
            if any(d is None for d in dirs):
                raise ValueError(f"{side}: missing complete four-level gate runs")
            sides.append(",".join(str(d) for d in dirs))
            run_sides.append(dict(zip(LEVELS, dirs)))
        rc = check_gate([*sides, "--kind", "gate", "--json", str(path)])
        result = json.loads(path.read_text()) if path.exists() else {"pass": False, "rows": []}
        result["ckpt_key"] = key
        mtp = compare_levels(*run_sides, min_questions=30)
        result["mtp_refresh_gate"] = mtp
        result["mtp_refresh_required"] = mtp["refresh_required"]
        result["pass"] = bool(result["pass"] and mtp["eligible"] and not mtp["refresh_required"])
        if not mtp["eligible"]:
            result["error"] = mtp["reason"]
        path.write_text(json.dumps(result, indent=2) + "\n")
        if rc or not result["pass"] or result["mtp_refresh_required"]:
            raise ValueError(f"{key}: gate failed; see {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("pilot", "gate", "agreement", "eval", "confirm"))
    ap.add_argument("--ckpt", action="append", help="repeat to select checkpoints; default core grid")
    ap.add_argument("--option", choices=("tools", "cap8k", "bo3"))
    ap.add_argument("--eval-file", default="evals/placeholder.jsonl")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--budgets", default="results/budgets.json")
    ap.add_argument("--gate-root", help="default <results-root>/gates")
    ap.add_argument("--questions-per-student", type=int, default=2)
    ap.add_argument("--latency-target", type=float, default=30.0)
    ap.add_argument("--judge")
    ap.add_argument("--judge-base-url")
    ap.add_argument("--job-time", default="03:00:00", help="Slurm time limit per server launch")
    ap.add_argument("--execute", action="store_true", help="submit jobs sequentially on Rowdy")
    a = ap.parse_args(argv)
    root = Path(a.results_root)
    keys = a.ckpt or core_checkpoint_keys()
    gate_root = Path(a.gate_root) if a.gate_root else root / "gates"
    if (min(a.questions_per_student, a.latency_target) <= 0 or not math.isfinite(a.latency_target)
            or bool(a.judge) != bool(a.judge_base_url)):
        ap.error("positive load controls required; --judge and --judge-base-url go together")
    if not Path(a.eval_file).is_file():
        ap.error(f"missing eval file: {a.eval_file}")
    try:
        if a.stage == "confirm":
            from sweep.registry import parse_config_id
            with (root / "frontier.csv").open(newline="") as f:
                configs = list(csv.DictReader(f))
            launches = []
            for config in configs:
                if str(config.get("layer_latency")) != "1":
                    continue
                p = parse_config_id(config["config_id"])
                if a.ckpt and p["ckpt_key"] not in keys:
                    continue
                launches.append(Launch(p["ckpt_key"], p["k"], (p["level"],), "eval", False,
                                       p["option"], "card", 3))
            if not launches:
                raise ValueError("no latency-frontier picks available for confirmation")
        else:
            best = None
            if a.stage == "eval" and a.option != "bo3":
                from sweep.mtp_check import best_all
                best = best_all(ckpts=keys, results_root=root)
            launches = plan_launches(a.stage, keys, best, a.option)
        manifest = []
        for launch in launches:
            errors = []
            if not resolve(launch.key).exists:
                errors.append("checkpoint is not present on this host")
            if a.stage in ("agreement", "eval", "confirm"):
                try:
                    require_gate(launch.key, gate_root)
                except ValueError as e:
                    errors.append(str(e))
            from sweep.reasoning import load_budgets, request_extras
            for level in launch.levels:
                try:
                    request_extras(resolve(launch.key).model, level, load_budgets(a.budgets))
                except KeyError as e:
                    errors.append(str(e))
            command, env = launch_command(launch, eval_file=a.eval_file, results_root=a.results_root,
                                          questions_per_student=a.questions_per_student,
                                          latency_target=a.latency_target)
            env.update(BUDGETS=a.budgets, JUDGE=a.judge or "", JUDGE_BASE_URL=a.judge_base_url or "")
            command[3:3] = ["--time", a.job_time]
            if a.stage == "confirm":
                env.update(STRESS_EXTRA="1")
            manifest.append({**asdict(launch), "command": command, "env": env, "blocked": errors})
        if not a.execute:
            print(json.dumps({"stage": a.stage, "launches": manifest}, indent=2))
            return 0
        blocked = [x for x in manifest if x["blocked"]]
        if blocked:
            raise ValueError("preflight failed: " + "; ".join(f"{x['key']}: {x['blocked']}" for x in blocked))
        for item in manifest:
            print(shlex.join(item["command"]), flush=True)
            subprocess.run(item["command"], env={**os.environ, **item["env"]}, check=True)
        if a.stage == "gate":
            finalize_gates(keys, root, gate_root)
        elif a.stage == "agreement" and a.option != "bo3":
            from sweep.mtp_check import best_all
            (root / "mtp_best.json").write_text(json.dumps(best_all(ckpts=keys, results_root=root), indent=2))
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as e:
        ap.exit(1, f"pipeline: {e}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
