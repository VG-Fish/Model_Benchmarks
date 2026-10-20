"""Queue outages, lost acknowledgments and download failures must not duplicate GPU work."""
import argparse
import json
from pathlib import Path
import subprocess


REV = "b" * 40


def setup(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"artifacts": [
        {"key": "small", "repo_id": "org/small", "revision": REV},
        {"key": "large", "repo_id": "org/large", "revision": REV}]}))
    args = argparse.Namespace(manifest=manifest, keys=["small", "large"], lane="test",
        checkpoint_root=tmp_path / "checkpoints", results_root=tmp_path / "results",
        source=tmp_path / "source", time_limit="02:00:00", user="tester")
    args.results_root.mkdir()
    (args.checkpoint_root / "downloads").mkdir(parents=True)
    return args


def downloaded(args, key, **changes):
    (args.checkpoint_root / "downloads" / f"{key}.json").write_text(json.dumps({
        "key": key, "repo_id": f"org/{key}", "revision": REV, "complete": True,
        "status": "complete", **changes}))


class Scheduler:
    def __init__(self, queue="", idle=3, unavailable=False, ambiguous=False, accounting=""):
        self.queue, self.idle, self.unavailable = queue, idle, unavailable
        self.ambiguous, self.accounting = ambiguous, accounting
        self.submitted = []

    def __call__(self, command, **kwargs):
        if command[0] == "squeue":
            if self.unavailable:
                return subprocess.CompletedProcess(command, 1, "", "scheduler down")
            return subprocess.CompletedProcess(command, 0, self.queue, "")
        if command[0] == "sinfo":
            return subprocess.CompletedProcess(command, 0,
                "\n".join(f"c{i:03d}|idle" for i in range(self.idle)), "")
        if command[0] == "sacct":
            return subprocess.CompletedProcess(command, 0, self.accounting, "")
        if command[0] == "sbatch":
            self.submitted.append(command)
            if self.ambiguous:
                raise subprocess.TimeoutExpired(command, 60)
            return subprocess.CompletedProcess(command, 0, "1234\n", "")
        raise AssertionError(command)


def test_scheduler_outage_never_means_empty_queue(tmp_path):
    from sweep.additional_queue import cycle
    args = setup(tmp_path)
    downloaded(args, "small")
    scheduler = Scheduler(unavailable=True)
    state = cycle(args, invoke=scheduler)
    assert scheduler.submitted == [] and state["status"] == "waiting_scheduler"


def test_waits_for_total_limit_and_leaves_one_idle_node(tmp_path):
    from sweep.additional_queue import cycle
    args = setup(tmp_path)
    downloaded(args, "small")
    for scheduler in [Scheduler(queue="1|a\n2|b\n3|c\n4|d"), Scheduler(idle=1)]:
        cycle(args, invoke=scheduler)
        assert scheduler.submitted == []


def test_skips_unready_model_and_saves_single_ready_submission(tmp_path):
    from sweep.additional_queue import cycle
    args = setup(tmp_path)
    downloaded(args, "large")
    scheduler = Scheduler()
    state = cycle(args, invoke=scheduler)
    assert len(scheduler.submitted) == 1
    assert state["models"]["large"]["job_id"] == "1234"
    assert state["models"]["small"]["status"] == "waiting_download"
    assert "large" in scheduler.submitted[0]


def test_wrong_revision_receipt_cannot_start_a_job(tmp_path):
    from sweep.additional_queue import cycle
    args = setup(tmp_path)
    downloaded(args, "small", revision="c" * 40)
    scheduler = Scheduler()
    state = cycle(args, invoke=scheduler)
    assert scheduler.submitted == []
    assert state["models"]["small"]["status"] == "download_mismatch"


def test_lost_submit_acknowledgment_cannot_retry_blindly(tmp_path):
    from sweep.additional_queue import cycle
    args = setup(tmp_path)
    downloaded(args, "small")
    scheduler = Scheduler(ambiguous=True)
    first = cycle(args, invoke=scheduler)
    second = cycle(args, invoke=scheduler)
    assert len(scheduler.submitted) == 1
    assert first["models"]["small"]["status"] == "submission_unknown"
    assert second["status"] == "needs_reconciliation"


def test_active_job_blocks_second_submission_in_same_lane(tmp_path):
    from sweep.additional_queue import cycle
    args = setup(tmp_path)
    downloaded(args, "small")
    downloaded(args, "large")
    scheduler = Scheduler()
    cycle(args, invoke=scheduler)
    scheduler.queue = "1234|ev-add-test-small"
    state = cycle(args, invoke=scheduler)
    assert len(scheduler.submitted) == 1 and state["status"] == "waiting_job"


def test_disappeared_job_waits_for_accounting_then_records_real_failure(tmp_path):
    from sweep.additional_queue import cycle
    args = setup(tmp_path)
    downloaded(args, "small")
    scheduler = Scheduler()
    cycle(args, invoke=scheduler)
    state = cycle(args, invoke=scheduler)
    assert state["status"] == "waiting_accounting" and len(scheduler.submitted) == 1
    scheduler.accounting = "1234|FAILED|1:0\n"
    state = cycle(args, invoke=scheduler)
    assert state["models"]["small"]["status"] == "failed"
    assert len(scheduler.submitted) == 1


def test_pending_jobs_reserve_idle_nodes_before_sinfo_updates(tmp_path):
    from sweep.additional_queue import cycle
    args = setup(tmp_path)
    downloaded(args, "small")
    scheduler = Scheduler(queue="10|other-a|PENDING\n11|other-b|CONFIGURING", idle=3)
    state = cycle(args, invoke=scheduler)
    assert scheduler.submitted == [] and state["status"] == "waiting_nodes"


def test_download_retry_recovers_without_resetting_queue_or_resubmitting_gpu_work(tmp_path):
    from sweep.additional_queue import cycle
    args = setup(tmp_path)
    downloaded(args, "small", complete=False, status="failed")
    scheduler = Scheduler()
    first = cycle(args, invoke=scheduler)
    assert first["models"]["small"]["status"] == "download_failed"
    downloaded(args, "small")
    recovered = cycle(args, invoke=scheduler)
    assert recovered["models"]["small"]["status"] == "submitted"
    assert len(scheduler.submitted) == 1
