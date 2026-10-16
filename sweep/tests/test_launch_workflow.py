"""Exercise the actual batch script with lightweight shell stand-ins for GPU operations."""
import json
import os
from pathlib import Path
import subprocess


SCRIPT = Path(__file__).resolve().parents[1] / "launch.sbatch"


def run_launch(tmp_path, **overrides):
    (tmp_path / "sweep").mkdir()
    (tmp_path / "sweep" / "serve_lib.sh").write_text('''
sweep_serve_start() {
  SWEEP_SERVER_DIR="$3"
  mkdir -p "$SWEEP_SERVER_DIR"
  SWEEP_BASE_URL=http://localhost:8000/v1
  SWEEP_JOB_END=$(( $(date +%s) + 3600 ))
}
sweep_serve_wait() { return 0; }
sweep_serve_stop() { return 0; }
''')
    ctr = tmp_path / "ctr"
    ctr.write_text('''#!/usr/bin/env python3
import json, os, sys
with open(os.environ['COMMAND_LOG'], 'a') as f:
    f.write(json.dumps(sys.argv[1:]) + '\\n')
raise SystemExit(int(os.environ.get('EVAL_EXIT', '0')) if 'sweep.run_eval' in sys.argv else 0)
''')
    ctr.chmod(0o755)
    log = tmp_path / "commands.jsonl"
    result = subprocess.run(["bash", str(SCRIPT), "ornith9b-bf16-base", "0", "eval", "off", "course questions.jsonl"],
                            env={**os.environ, "SWEEP_ROOT": str(tmp_path), "COMMAND_LOG": str(log),
                                 "SLURM_JOB_ID": "123", **overrides}, capture_output=True, text=True)
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return result, calls


def test_eval_and_stress_share_server_and_inputs(tmp_path):
    result, calls = run_launch(tmp_path, STRESS="1", QUESTIONS_PER_STUDENT="3", LATENCY_TARGET="45")
    assert result.returncode == 0, result.stderr
    measured = [c for c in calls if c[:3] == ["python", "-m", "sweep.run_eval"]][0]
    stress = [c for c in calls if c[:3] == ["python", "-m", "sweep.stress"]][0]
    assert measured[measured.index("--eval-file") + 1] == "course questions.jsonl"
    assert stress[stress.index("--eval-file") + 1] == "course questions.jsonl"
    assert measured[measured.index("--server-dir") + 1] == stress[stress.index("--server-dir") + 1]
    assert stress[stress.index("--questions-per-student") + 1] == "3"
    assert stress[stress.index("--latency-target") + 1] == "45"


def test_failed_eval_does_not_start_a_capacity_ramp(tmp_path):
    result, calls = run_launch(tmp_path, STRESS="1", EVAL_EXIT="1")
    assert result.returncode == 1
    assert not any("sweep.stress" in c for c in calls)


def test_confirmation_runs_three_supplemental_workloads(tmp_path):
    result, calls = run_launch(tmp_path, STRESS="0", STRESS_EXTRA="1")
    assert result.returncode == 0, result.stderr
    extra = [c for c in calls if "sweep.stress" in c]
    assert len(extra) == 3
    assert any("open" in c for c in extra)
    assert any("2048" in c for c in extra)
    assert any("8192" in c for c in extra)
