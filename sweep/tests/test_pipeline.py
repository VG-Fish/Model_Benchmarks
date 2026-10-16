"""The staged sweep must neither invent checkpoints nor bypass decoding gates."""
import json

import pytest

from sweep import pipeline


def test_agreement_matrix_covers_144_configs_in_36_launches():
    launches = pipeline.plan_launches("agreement")
    assert len(launches) == 36
    assert sum(len(x.levels) for x in launches) == 144
    assert all(x.kind == "mtpcheck" and x.stress for x in launches)


def test_eval_runs_baseline_and_selected_depth_with_one_launch_per_group():
    best = {"ornith9b-bf16-base": {
        level: {"best_k": k, "depths": {str(k): {"eligible": True}}}
        for level, k in zip(("off", "low", "medium", "high"), (0, 1, 2, 1))
    }}
    launches = pipeline.plan_launches("eval", keys=["ornith9b-bf16-base"], best=best)
    assert [(x.k, x.levels) for x in launches] == [
        (0, ("off", "low", "medium", "high")), (1, ("low", "high")), (2, ("medium",)),
    ]


def test_eval_requires_verified_depth_selection_for_every_level():
    with pytest.raises(ValueError, match="agreement"):
        pipeline.plan_launches("eval", keys=["ornith9b-bf16-base"], best={})


def test_best_of_three_is_evaluated_without_an_exact_match_gate():
    launches = pipeline.plan_launches("eval", keys=["ornith9b-bf16-base"], option="bo3")
    assert len(launches) == 1 and launches[0].k == 0
    assert launches[0].option == "bo3"


def test_pilot_uses_only_untuned_budget_models():
    launches = pipeline.plan_launches("pilot")
    assert {x.key for x in launches} == {"ornith9b-bf16-base", "q36a3b-nvfp4-base"}
    assert all(x.k == 0 and x.levels == ("high",) and not x.stress for x in launches)


def test_tuned_checkpoint_requires_four_level_gate(tmp_path):
    with pytest.raises(ValueError, match="gate"):
        pipeline.require_gate("ornith9b-bf16-qlora", tmp_path)
    p = tmp_path / "ornith9b-bf16-qlora.json"
    p.write_text(json.dumps({"pass": True, "rows": [{"level": "high", "passed": True}]}))
    with pytest.raises(ValueError, match="gate"):
        pipeline.require_gate("ornith9b-bf16-qlora", tmp_path)


def test_launch_command_passes_eval_path_as_one_argument():
    x = pipeline.plan_launches("agreement", keys=["ornith9b-bf16-base"])[0]
    command, env = pipeline.launch_command(x, eval_file="evals/course questions.jsonl",
                                          results_root="results", questions_per_student=3,
                                          latency_target=30)
    assert command[-1] == "evals/course questions.jsonl"
    assert "--wait" in command
    assert env["STRESS"] == "1" and env["QUESTIONS_PER_STUDENT"] == "3"


def test_confirmation_selects_actual_frontier_csv(tmp_path, capsys):
    (tmp_path / "frontier.csv").write_text(
        "config_id,layer_latency\nornith9b-bf16-base.off.mtp0,1\nornith9b-bf16-base.high.mtp0,2\n")
    assert pipeline.main(["confirm", "--results-root", str(tmp_path)]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert len(manifest["launches"]) == 1
    item = manifest["launches"][0]
    assert item["sampling"] == "card" and item["seeds"] == 3
    assert item["env"]["STRESS_EXTRA"] == "1"


def test_valid_gate_is_accepted_for_a_tuned_checkpoint(tmp_path):
    (tmp_path / "ornith9b-bf16-qlora.json").write_text(json.dumps({
        "pass": True, "mtp_refresh_required": False,
        "rows": [{"level": level, "passed": True, "n": 30} for level in ("off", "low", "medium", "high")],
    }))
    pipeline.require_gate("ornith9b-bf16-qlora", tmp_path)


@pytest.mark.parametrize(("tuned_accepted", "finish_reason", "passes"), [
    (780, "stop", True), (600, "stop", False), (780, "length", False),
])
def test_gate_finalizer_checks_thinking_and_natural_mtp_evidence(tmp_path, tuned_accepted, finish_reason, passes):
    for train, accepted in (("base", 800), ("qlora", tuned_accepted)):
        for level, thinking in (("off", 0), ("low", 100), ("medium", 200), ("high", 300)):
            key = f"ornith9b-bf16-{train}"
            cid = f"{key}.{level}.mtp1"
            run = tmp_path / "runs" / cid / "gate-20261016T120000"
            run.mkdir(parents=True)
            (run / "run_meta.json").write_text(json.dumps({
                "config_id": cid, "ckpt_key": key, "level": level, "k": 1, "kind": "gate",
                "complete": True, "sampling": "greedy", "n_samples": 1, "concurrency": 8,
                "eval_sha256_16": "same-held-out-set", "n_requests": 30, "n_done": 30,
                "request_extras": {"level": level}, "spec_decode_delta": {
                    "spec_decode_num_drafts": 1000, "spec_decode_num_draft_tokens": 1000,
                    "spec_decode_num_accepted_tokens": accepted,
                },
            }))
            (run / "records.jsonl").write_text("".join(json.dumps({
                "config_id": cid, "level": level, "kind": "gate", "question_id": f"q{i}",
                "reasoning_tokens": thinking, "seed": 0, "temperature": 0, "n_samples": 1,
                "error": "", "finish_reason": finish_reason if train == "qlora" else "stop",
                "answer_text": "5 V",
            }) + "\n" for i in range(30)))
    gates = tmp_path / "gates"
    if passes:
        pipeline.finalize_gates(["ornith9b-bf16-qlora"], tmp_path, gates)
        pipeline.require_gate("ornith9b-bf16-qlora", gates)
    else:
        with pytest.raises(ValueError, match="gate failed"):
            pipeline.finalize_gates(["ornith9b-bf16-qlora"], tmp_path, gates)
        with pytest.raises(ValueError, match="gate"):
            pipeline.require_gate("ornith9b-bf16-qlora", gates)
