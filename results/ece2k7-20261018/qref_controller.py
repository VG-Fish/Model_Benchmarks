"""Durable serial queue for authorized ECE2k7 reference baselines."""
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

SOURCE = Path("/scratch/rowdy/gopal21/gb10_sweep/evals/ece2k7-20261018/source")
RESULTS = Path("/home/gopal21/AI_ECE_Tutor/Model_Benchmarks/results/ece2k7-20261018")
PREFIX = "ev-qref-"
STATUS = RESULTS / "qref_status.json"
PROFILES = RESULTS / "qref_profiles.json"
lock = (RESULTS / "qref_controller.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
os.chdir(SOURCE)
profiles = json.loads(PROFILES.read_text())
status = {"controller_pid": os.getpid(), "source": str(SOURCE), "results_root": str(RESULTS),
          "dataset": "evals/ece2k7.jsonl", "baseline": {"level": "off", "k": 0,
          "concurrency": 8, "answer_max_tokens": 2048, "temperature": 0},
          "models": [{**p, "status": "planned"} for p in profiles]}

def now():
    return datetime.now(timezone.utc).isoformat()

def save():
    status["updated_utc"] = now()
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2) + "\n")
    tmp.replace(STATUS)

def command(args, timeout=60, env=None):
    return subprocess.run(args, text=True, capture_output=True, timeout=timeout, env=env)

save()
for row in status["models"]:
    try:
        row.update(status="waiting_queue", started_utc=now())
        save()
        while True:
            queue = command(["squeue", "-u", "gopal21", "-h", "-o", "%j"])
            if queue.returncode:
                row["queue_error"] = queue.stderr[-1000:]
                save()
                time.sleep(20)
                continue
            names = queue.stdout.splitlines()
            if len(names) < 4 and not any(n.startswith(PREFIX) for n in names):
                break
            time.sleep(20)
        env = {**os.environ, "SWEEP_ROOT": str(SOURCE), "RESULTS_ROOT": str(RESULTS),
               "EVAL_FILE": "evals/ece2k7.jsonl", "CONC": "8", "SWEEP_JOB_PREFIX": PREFIX,
               "ADAPTER_PATH": row.get("adapter", ""), "EXTRA_SERVE_ARGS": ""}
        args = ["bash", "sweep/submit.sh", "--parsable", "--time", "01:00:00", "-J",
                PREFIX + row["label"], "sweep/reference.sbatch", row["model"], row["name"],
                row["label"], row["fmt"], "qwen3", row["moe"]]
        submitted = command(args, env=env)
        row["submit_stdout"], row["submit_stderr"] = submitted.stdout, submitted.stderr
        if submitted.returncode:
            row.update(status="submission_failed", finished_utc=now())
            save()
            continue
        job_id = submitted.stdout.strip().split(";")[0].splitlines()[-1]
        if not job_id.isdigit():
            raise RuntimeError("unexpected sbatch job ID: " + repr(job_id))
        row.update(status="submitted", job_id=job_id, submitted_utc=now(), submit_command=args)
        save()
        print(now(), row["label"], "job", job_id, flush=True)
        while True:
            queue = command(["squeue", "-j", job_id, "-h", "-o", "%T"])
            if queue.returncode:
                row["queue_error"] = queue.stderr[-1000:]
                save()
                time.sleep(20)
                continue
            if not queue.stdout.strip():
                break
            row["slurm_state"] = queue.stdout.strip()
            row["status"] = "running" if "RUNNING" in queue.stdout else "queued"
            save()
            time.sleep(20)
        accounting = command(["sacct", "-j", job_id, "-n", "-P", "-o", "JobIDRaw,State,ExitCode"])
        row["accounting"] = accounting.stdout
        row["accounting_stderr"] = accounting.stderr
        train = "qlora" if row.get("adapter") else "base"
        cid = row["label"] + "-" + row["fmt"] + "-" + train + ".off.mtp0"
        runs = sorted((RESULTS / "runs" / cid).glob("eval-*/summary.json"))
        summary = json.loads(runs[-1].read_text()) if runs else {}
        row["summary"] = summary
        row["status"] = ("completed" if summary.get("complete") and not summary.get("n_errors")
                         and not summary.get("grade_error") else "failed")
        row["finished_utc"] = now()
        save()
    except Exception as exc:
        row.update(status="controller_error", error=f"{type(exc).__name__}: {exc}", finished_utc=now())
        save()
        print(now(), row["label"], row["error"], flush=True)
status["finished_utc"] = now()
status["status"] = "finished"
save()
