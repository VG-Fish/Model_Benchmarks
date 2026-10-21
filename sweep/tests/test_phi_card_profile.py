"""Phi's supplemental sampling profile must retain bounded raw evidence and honest labels."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_both_worker_phases_use_explicit_publisher_sampling(monkeypatch, tmp_path):
    from sweep import phi_card_profile as profile
    monkeypatch.setattr(profile, "BASE_COMMAND", lambda *args: [
        "/ctr", "python3", "-m", "sweep.additional_eval", "--sampling", "greedy",
        "--kind", args[-1]])
    args = SimpleNamespace(ctr_path=Path("/ctr"))
    for kind in ("smoke", "eval"):
        command = profile.evaluator_command(args, {}, tmp_path, kind)
        assert command[3] == "sweep.phi_card_profile"
        cli = json.loads(command[command.index("--eval-args-json") + 1])
        assert cli[cli.index("--sampling") + 1] == "card"
        params = json.loads(cli[cli.index("--sampling-params") + 1])
        assert params == {"temperature": 0.8, "top_p": 0.95, "top_k": 50}
        assert ("--diagnostic" in command) is (kind == "smoke")


@pytest.mark.parametrize("record,allowed", [
    ({"error": "", "finish_reason": "stop", "answer_text": "2"}, True),
    ({"error": "", "finish_reason": "length", "answer_text": ""}, True),
    ({"error": "", "finish_reason": "stop", "answer_text": ""}, False),
    ({"error": "connection reset", "finish_reason": "", "answer_text": ""}, False),
])
def test_short_diagnostic_only_gates_full_warmup_not_profile_qualification(record, allowed):
    from sweep.phi_card_profile import allows_full_warmup
    assert allows_full_warmup(record) is allowed


def test_diagnostic_persists_first_greedy_record_before_card_failure(monkeypatch, tmp_path):
    from sweep import phi_card_profile as profile

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    calls = []

    async def request(client, model, messages, context, **kwargs):
        calls.append((messages, kwargs))
        if len(calls) == 2:
            assert (tmp_path / "phi_warmup_greedy.json").exists()
        return {"answer_text": "" if len(calls) == 2 else "done", "reasoning_text": "raw reasoning",
                "reasoning_tokens": 40, "answer_tokens": 2, "finish_reason": "stop",
                "error": "server_error" if len(calls) == 2 else "", "max_tokens": 1024}

    warmup = [[{"role": "user", "content": "actual warmup"}]] * 8
    monkeypatch.setattr(profile, "make_client", lambda *args: Client())
    monkeypatch.setattr(profile, "run_request", request)
    monkeypatch.setattr(profile, "warmup_messages", lambda *args: warmup)
    args = SimpleNamespace(base_url="http://localhost/v1", served_name="phi", seed=0,
                           warmup_file=tmp_path / "warmup", concurrency=8, request_extras={},
                           server_dir=str(tmp_path), eval_file=tmp_path / "evals")
    assert not asyncio.run(profile.diagnose(args, []))
    for name in ("greedy", "card"):
        evidence = json.loads((tmp_path / f"phi_warmup_{name}.json").read_text())
        assert evidence["messages"] == warmup[0]
        assert evidence["max_tokens"] == 1024
        assert evidence["qualifies_full_profile"] is False
        assert evidence["record"]["reasoning_text"] == "raw reasoning"
    assert all(kwargs["max_tokens"] == 1024 for _, kwargs in calls)


def test_refuses_to_apply_phi_override_to_another_artifact():
    from sweep.phi_card_profile import require_phi_artifact
    with pytest.raises(ValueError, match="Phi"):
        require_phi_artifact({"key": "other", "repo_id": "other/model", "launch": {"family": "phi"}})


def test_accepts_the_actual_pinned_manifest_and_supported_family_alias():
    from sweep.phi_card_profile import require_phi_artifact
    path = Path(__file__).resolve().parents[1] / "phi_card_profile.json"
    artifact = json.loads(path.read_text())["artifacts"][0]
    assert artifact["launch"]["family"] == "phi4"
    require_phi_artifact(artifact)


def test_saved_card_run_is_explicitly_supplemental(monkeypatch, tmp_path):
    from sweep import phi_card_profile as profile
    args = SimpleNamespace(out_root=tmp_path, checkpoint_key="phi", mode="native")
    destination = tmp_path / "runs/phi.native.mtp0/eval-new"

    async def evaluate(actual_args):
        assert actual_args is args
        destination.mkdir(parents=True)
        (destination / "run_meta.json").write_text(json.dumps({
            "additional_model_baseline": True, "sampling": "card", "sampling_params": profile.CARD_PARAMS}))
        return 0

    monkeypatch.setattr(profile.additional_eval, "parse_args", lambda cli: args)
    monkeypatch.setattr(profile.additional_eval, "run", evaluate)
    assert asyncio.run(profile.client_phase([], False)) == 0
    metadata = json.loads((destination / "run_meta.json").read_text())
    assert metadata["additional_model_baseline"] is False
    assert metadata["supplemental_profile"] == "phi-publisher-card-sampling"
    assert metadata["sampling"] == "card"
    assert metadata["sampling_params"] == profile.CARD_PARAMS
