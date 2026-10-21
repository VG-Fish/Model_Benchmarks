"""Bounded Phi diagnostics and an explicitly supplemental publisher-sampling run.

The existing worker owns serving, smoke/full coverage, shutdown and provenance.
This isolated entry point changes only its evaluator commands for one Phi artifact.
It never edits the primary manifest or resumes the original greedy result root.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys

from sweep import additional_eval, additional_sweep
from sweep.client import make_client, run_request
from sweep.run_eval import load_items, warmup_messages

BASE_COMMAND = additional_sweep.evaluator_command
CARD_PARAMS = {"temperature": 0.8, "top_p": 0.95, "top_k": 50}
CARD_SOURCE = "https://huggingface.co/microsoft/Phi-4-reasoning#usage"
PROFILE = "phi-publisher-card-sampling"
PHI_KEY = "phi4reasoning14b-bf16-base"
PHI_REVISION = "1de18ec97600877ce63dbf60c73b998da99f0195"


def require_phi_artifact(artifact):
    if (artifact.get("key") != PHI_KEY or artifact.get("repo_id") != "microsoft/Phi-4-reasoning"
            or artifact.get("revision") != PHI_REVISION
            or additional_eval.FAMILIES.get(artifact.get("launch", {}).get("family")) != "phi"):
        raise ValueError("this supplemental profile applies only to the pinned Phi artifact")


def evaluator_command(args, artifact, server_dir, kind):
    command = BASE_COMMAND(args, artifact, server_dir, kind)
    cli = command[4:]
    cli[cli.index("--sampling") + 1] = "card"
    cli += ["--sampling-params", json.dumps(CARD_PARAMS)]
    return [str(args.ctr_path), "python3", "-m", "sweep.phi_card_profile", "--client-phase",
            "--eval-args-json", json.dumps(cli), *(["--diagnostic"] if kind == "smoke" else [])]


def allows_full_warmup(record):
    """A length-limited short probe is inconclusive; it never qualifies the full profile."""
    return not record.get("error") and (
        record.get("finish_reason") == "length"
        or (record.get("finish_reason") == "stop" and bool(record.get("answer_text", "").strip())))


async def diagnose(args, items):
    # Match the first real warmup exactly, rather than substituting an easier prompt.
    message = warmup_messages(args.warmup_file, items, args.concurrency)[0]
    directory = Path(args.server_dir)
    async with make_client(args.base_url) as client:
        for name, params in (("greedy", {"temperature": 0.0}), ("card", CARD_PARAMS)):
            context = {"config_id": PROFILE, "question_id": "actual_warmup_0",
                       "kind": "diagnostic", "level": "native", "mechanism": "native_reasoning",
                       "temperature": params["temperature"], "seed": args.seed, "concurrency": 1}
            record = await run_request(client, args.served_name, message, context, max_tokens=1024,
                                       extra_body=args.request_extras, sampling=params, seed=args.seed)
            evidence = {"profile": name, "sampling_params": params, "sampling_source": CARD_SOURCE,
                        "messages": message, "max_tokens": 1024, "seed": args.seed,
                        "qualifies_full_profile": False,
                        "note": "A 1024-token single-prompt probe does not qualify the eight-request 6144-token profile.",
                        "record": record}
            if args.warmup_file.exists():
                evidence["warmup_file_sha256"] = hashlib.sha256(args.warmup_file.read_bytes()).hexdigest()
            additional_sweep.atomic_json(directory / f"phi_warmup_{name}.json", evidence)
    return allows_full_warmup(record)


async def client_phase(cli, diagnostic):
    args = additional_eval.parse_args(cli)
    if diagnostic and not await diagnose(args, load_items(args.eval_file)):
        print(json.dumps({"profile": PROFILE, "status": "short_card_diagnostic_failed"}), flush=True)
        return 1
    # The normal evaluator still requires eight valid full-budget warmups before smoke/full evaluation.
    parent = args.out_root / "runs" / f"{args.checkpoint_key}.{args.mode}.mtp0"
    before = set(parent.glob("*")) if parent.exists() else set()
    result = await additional_eval.run(args)
    for directory in set(parent.glob("*")) - before:
        path = directory / "run_meta.json"
        if path.exists():
            metadata = json.loads(path.read_text())
            metadata.update(additional_model_baseline=False, supplemental_profile=PROFILE,
                            sampling_source=CARD_SOURCE,
                            profile_note="Publisher sampling; not comparable as a greedy baseline. "
                                         "Native reasoning retained; total completion cap remains 6144.")
            additional_sweep.atomic_json(path, metadata)
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--client-phase" in argv:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--client-phase", action="store_true")
        parser.add_argument("--eval-args-json", required=True)
        parser.add_argument("--diagnostic", action="store_true")
        args = parser.parse_args(argv)
        return asyncio.run(client_phase(json.loads(args.eval_args_json), args.diagnostic))
    args = additional_sweep.parse_args(argv)
    if not args.key or args.aggregate:
        raise ValueError("Phi supplemental profile requires exactly one --key")
    artifact = additional_sweep.load_artifact(args.manifest, args.key)
    require_phi_artifact(artifact)
    if "supplemental" not in args.results_root.parts:
        raise ValueError("Phi card sampling requires a separate supplemental results directory")
    additional_sweep.evaluator_command = evaluator_command
    try:
        return additional_sweep.main(argv)
    finally:
        additional_sweep.evaluator_command = BASE_COMMAND


if __name__ == "__main__":
    raise SystemExit(main())
