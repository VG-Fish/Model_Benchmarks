"""Synthetic-run-dir tests for gate.py.  python -m pytest quant_qlora/qlora/tests  (or run this file)."""

import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gate  # noqa: E402

BASE_THINK = {"off": 0, "low": 300, "medium": 900, "high": 2400}


def write_runs(root: Path, ckpt: str, scale: dict, n_q=30, seed=0, split_levels=True, extra=None):
    """CONTRACTS layout: results/runs/<config_id>/pilot-<stamp>/records.jsonl, one config id per level."""
    rng = random.Random(seed)
    recs_by_dir = {}
    for lv, mean in BASE_THINK.items():
        if scale.get(lv) is None:
            continue
        cid = f"{ckpt}.{lv}.mtp0"
        d = root / "runs" / (cid if split_levels else f"{ckpt}.all.mtp0") / "pilot-20261015T000000"
        for q in range(n_q):
            base = mean * (0.5 + rng.random())  # per-question spread, same seed on both sides
            recs_by_dir.setdefault(d, []).append({
                "config_id": cid, "question_id": f"q{q:02d}", "kind": "pilot", "level": lv,
                "reasoning_tokens": round(base * scale[lv]) + (scale.get("off_add", 0) if lv == "off" else 0),
                "error": None})
    for d, recs in recs_by_dir.items():
        d.mkdir(parents=True, exist_ok=True)
        recs += (extra or [])
        (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return root / "runs"


def run(tuned, untuned, *extra):
    return gate.main([str(tuned), str(untuned), *extra])


def test_pass_within_tolerance():
    with tempfile.TemporaryDirectory() as t:
        u = write_runs(Path(t) / "u", "ornith9b-bf16-base", {"off": 1, "low": 1, "medium": 1, "high": 1})
        q = write_runs(Path(t) / "q", "ornith9b-bf16-qlora", {"off": 1, "low": 0.85, "medium": 1.1, "high": 1.19})
        assert run(q, u) == 0


def test_fail_one_level_too_long():
    with tempfile.TemporaryDirectory() as t:
        u = write_runs(Path(t) / "u", "ornith9b-bf16-base", {"off": 1, "low": 1, "medium": 1, "high": 1})
        q = write_runs(Path(t) / "q", "ornith9b-bf16-qlora", {"off": 1, "low": 1, "medium": 1, "high": 1.3})
        js = Path(t) / "gate.json"
        assert run(q, u, "--json", str(js)) == 1
        rows = {r["level"]: r for r in json.loads(js.read_text())["rows"]}
        assert not rows["high"]["passed"] and rows["medium"]["passed"] and rows["off"]["passed"]
        assert rows["high"]["n"] == 30


def test_fail_too_short():  # erasing the thinking is as bad as bloating it
    with tempfile.TemporaryDirectory() as t:
        u = write_runs(Path(t) / "u", "swift27b-bf16-base", {"off": 1, "low": 1, "medium": 1, "high": 1})
        q = write_runs(Path(t) / "q", "swift27b-bf16-qlora", {"off": 1, "low": 0.5, "medium": 1, "high": 1})
        assert run(q, u) == 1


def test_off_level_floor():
    with tempfile.TemporaryDirectory() as t:
        u = write_runs(Path(t) / "u", "a-bf16-base", {"off": 1, "low": 1, "medium": 1, "high": 1})
        q = write_runs(Path(t) / "q", "a-bf16-qlora", {"off": 1, "off_add": 5, "low": 1, "medium": 1, "high": 1})
        assert run(q, u) == 1  # thinking-off stays off under the plan's default gate
        assert run(q, u, "--floor", "32") == 0  # explicit legacy floor: 5/32 = 16%
        q2 = write_runs(Path(t) / "q2", "a-bf16-qlora", {"off": 1, "off_add": 100, "low": 1, "medium": 1, "high": 1})
        assert run(q2, u) == 1


def test_missing_level_fails():
    with tempfile.TemporaryDirectory() as t:
        u = write_runs(Path(t) / "u", "a-bf16-base", {"off": 1, "low": 1, "medium": 1, "high": 1})
        q = write_runs(Path(t) / "q", "a-bf16-qlora", {"off": 1, "low": 1, "medium": 1, "high": None})
        assert run(q, u) == 1


def test_errors_fail_and_other_kinds_are_ignored_single_dir_and_comma_list():
    junk = [{"config_id": "a-bf16-qlora.high.mtp0", "question_id": "q00", "kind": "pilot", "level": "high",
             "reasoning_tokens": 99999, "error": "timeout"},
            {"config_id": "a-bf16-qlora.high.mtp0", "question_id": "q01", "kind": "eval", "level": "high",
             "reasoning_tokens": 99999, "error": None}]
    with tempfile.TemporaryDirectory() as t:
        u = write_runs(Path(t) / "u", "a-bf16-base", {"off": 1, "low": 1, "medium": 1, "high": 1}, split_levels=False)
        q = write_runs(Path(t) / "q", "a-bf16-qlora", {"off": 1, "low": 1, "medium": 1, "high": 1}, extra=junk)
        single = next(u.rglob("records.jsonl")).parent  # one run dir holding every level
        listed = ",".join(str(p.parent) for p in q.rglob("records.jsonl"))
        assert gate.main([listed, str(single)]) == 1


def test_missing_both_sides_level_cannot_pass():
    with tempfile.TemporaryDirectory() as t:
        u = write_runs(Path(t) / "u", "a-bf16-base", {"off": None, "low": None, "medium": None, "high": 1})
        q = write_runs(Path(t) / "q", "a-bf16-qlora", {"off": None, "low": None, "medium": None, "high": 1})
        assert run(q, u) == 1


def test_matching_subset_cannot_hide_missing_questions():
    with tempfile.TemporaryDirectory() as t:
        u = write_runs(Path(t) / "u", "a-bf16-base", dict.fromkeys(BASE_THINK, 1))
        q = write_runs(Path(t) / "q", "a-bf16-qlora", dict.fromkeys(BASE_THINK, 1), n_q=29)
        assert run(q, u) == 1


def test_duplicate_observations_cannot_stand_in_for_thirty_questions():
    with tempfile.TemporaryDirectory() as t:
        u = write_runs(Path(t) / "u", "a-bf16-base", dict.fromkeys(BASE_THINK, 1), n_q=1)
        q = write_runs(Path(t) / "q", "a-bf16-qlora", dict.fromkeys(BASE_THINK, 1), n_q=1)
        assert run(q, u) == 1


def test_mixed_checkpoints_rejected():
    with tempfile.TemporaryDirectory() as t:
        write_runs(Path(t), "a-bf16-base", {"off": 1, "low": 1, "medium": 1, "high": 1})
        write_runs(Path(t), "a-bf16-qlora", {"off": 1, "low": 1, "medium": 1, "high": 1})
        assert run(Path(t) / "runs", Path(t) / "runs") == 2


def test_missing_dir():
    assert gate.main(["/nonexistent/x", "/nonexistent/y"]) == 2


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    sys.exit(1 if fails else 0)
