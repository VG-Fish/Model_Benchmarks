"""Durable one-job-per-agent queues for the additional-model benchmark.

Run on the login node. A shared submission lock enforces four total user jobs
and preserves one idle GB10 node. Unknown submission outcomes require reconciliation.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

from sweep.additional_download import save_json

TERMINAL = {"complete", "quality_issue", "failed", "download_failed", "download_mismatch"}
SLURM_TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
                  "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE"}


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def job_name(lane, key):
    name = f"ev-add-{lane}-{key}"
    return name if len(name) <= 100 else name[:88] + "-" + hashlib.sha256(name.encode()).hexdigest()[:10]


def cycle(args, *, invoke=subprocess.run):
    directory = args.results_root / "queues"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{args.lane}.json"
    manifest = read(args.manifest)
    artifacts = {entry["key"]: entry for entry in manifest["artifacts"]}
    if set(args.keys) - artifacts.keys():
        raise ValueError("queue contains unknown artifact keys")
    state = read(path, {"lane": args.lane, "models": {}, "created_epoch": time.time()})
    for key in args.keys:
        state["models"].setdefault(key, {"status": "waiting_download"})

    def save(status):
        state.update(status=status, updated_epoch=time.time())
        save_json(path, state)
        return state

    def command(argv):
        return invoke(argv, capture_output=True, text=True, timeout=60, cwd=args.source)

    # This lock serializes queue inspection plus sbatch across every agent lane.
    with (directory / "submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            queue = command(["squeue", "-u", args.user, "-h", "-o", "%i|%j|%T"])
        except (OSError, subprocess.SubprocessError) as error:
            state["scheduler_error"] = type(error).__name__
            return save("waiting_scheduler")
        if queue.returncode:
            state["scheduler_error"] = queue.stderr[-1000:]
            return save("waiting_scheduler")
        queue_rows = [line.split("|") for line in queue.stdout.splitlines() if "|" in line]
        jobs = [(row[0], row[1]) for row in queue_rows]
        reservations = sum(len(row) > 2 and row[2].strip() in {"PENDING", "CONFIGURING"}
                           for row in queue_rows)
        for key, model in state["models"].items():
            if model["status"] in {"submitting", "submission_unknown"}:
                matches = [jid for jid, name in jobs if name == model.get("job_name")]
                if len(matches) == 1:
                    model.update(status="submitted", job_id=matches[0])
                else:
                    return save("needs_reconciliation")
            if model["status"] == "submitted":
                if any(jid == model["job_id"] for jid, _ in jobs):
                    return save("waiting_job")
                accounting = command(["sacct", "-j", model["job_id"], "-n", "-P", "-o",
                                      "JobIDRaw,State,ExitCode"])
                records = [line.split("|") for line in accounting.stdout.splitlines()]
                terminal = next((r for r in records if len(r) >= 3 and r[0] == model["job_id"]
                                 and r[1].split()[0].rstrip("+") in SLURM_TERMINAL), None)
                if accounting.returncode or terminal is None:
                    return save("waiting_accounting")
                worker = read(args.results_root / "workers" / f"{key}.json", {})
                status = worker.get("status")
                model.update(status=status if status in {"complete", "quality_issue"} else "failed",
                             accounting=terminal, worker_status=status,
                             error=worker.get("error"), finished_epoch=time.time())
        if any(name.startswith(f"ev-add-{args.lane}-") for _, name in jobs):
            return save("waiting_job")
        ready = []
        for key in args.keys:
            model, artifact = state["models"][key], artifacts[key]
            receipt = read(args.checkpoint_root / "downloads" / f"{key}.json", {})
            if (model["status"] in {"download_failed", "download_mismatch"}
                    and not model.get("job_id") and receipt.get("complete") is True
                    and all(receipt.get(field) == artifact[field] for field in ("key", "repo_id", "revision"))):
                model.update(status="waiting_download", error=None)
            if model["status"] in TERMINAL:
                continue
            if receipt.get("status") == "failed":
                model.update(status="download_failed", error=receipt.get("error"))
            elif receipt.get("complete") is True:
                if any(receipt.get(field) != artifact[field] for field in ("key", "repo_id", "revision")):
                    model.update(status="download_mismatch")
                else:
                    ready.append(key)
        if all(m["status"] in TERMINAL for m in state["models"].values()):
            return save("finished")
        if not ready:
            return save("waiting_download")
        if len(jobs) >= 4:
            return save("waiting_slots")
        try:
            nodes = command(["sinfo", "-p", "gb10", "-N", "-h", "-o", "%N|%t"])
        except (OSError, subprocess.SubprocessError):
            return save("waiting_scheduler")
        idle = {line.split("|", 1)[0] for line in nodes.stdout.splitlines()
                if "|" in line and line.split("|", 1)[1].strip() == "idle"}
        # A pending job from any lane may consume an idle node before sinfo catches up.
        # Count pending/starting reservations conservatively, rather than using stale idle alone.
        if nodes.returncode or len(idle) - reservations <= 1:
            return save("waiting_nodes")
        key = ready[0]
        model = state["models"][key]
        name = job_name(args.lane, key)
        log = args.results_root / "slurm" / "%x-%j.out"
        log.parent.mkdir(exist_ok=True)
        argv = ["sbatch", "--parsable", "--time", args.time_limit, "--job-name", name,
                "--output", str(log), "--chdir", str(args.source),
                str(args.source / "sweep/additional.sbatch"), "--manifest", str(args.manifest),
                "--key", key, "--checkpoint-root", str(args.checkpoint_root),
                "--results-root", str(args.results_root)]
        model.update(status="submitting", job_name=name, command=argv, submitted_epoch=time.time())
        save("submitting")  # Persist intent before asking Slurm; never retry an unknown outcome.
        try:
            submitted = command(argv)
            job = submitted.stdout.strip().split(";")[0]
            if submitted.returncode or not re.fullmatch(r"[0-9]+", job):
                model.update(status="submission_unknown", error=submitted.stderr[-1000:])
            else:
                model.update(status="submitted", job_id=job)
        except (OSError, subprocess.SubprocessError) as error:
            model.update(status="submission_unknown", error=type(error).__name__)
        return save("waiting_job")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--lane", required=True)
    parser.add_argument("--keys", nargs="+", required=True)
    parser.add_argument("--time-limit", default="02:00:00")
    parser.add_argument("--user", default=os.environ.get("USER", "gopal21"))
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9_-]+", args.lane) or args.poll_seconds < 5:
        parser.error("invalid lane or polling interval")
    if len(args.keys) != len(set(args.keys)):
        parser.error("duplicate queue keys")
    args.results_root.mkdir(parents=True, exist_ok=True)
    with (args.results_root / f"queue-{args.lane}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            state = cycle(args)
            print(json.dumps({"lane": args.lane, "status": state["status"],
                              "models": {k: v["status"] for k, v in state["models"].items()}}), flush=True)
            if args.once or state["status"] == "finished":
                return 0 if all(m["status"] == "complete" for m in state["models"].values()) else 1
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
