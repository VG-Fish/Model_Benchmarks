"""Training data contracts, exercised without model/GPU dependencies."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import traces


def item(qid="train-1", question="What voltage is supplied by the source?"):
    return {"id": qid, "messages": [{"role": "user", "content": question}],
            "grading": {"type": "exact", "answers": ["5 V"]}}


def trace(level, answer="5 V", tokens=30, **extra):
    return {"question_id": "train-1", "level": level, "answer_text": answer,
            "reasoning_text": "Use the supplied context." if level != "off" else "",
            "reasoning_tokens": 10 if level != "off" else 0,
            "answer_tokens": tokens - (10 if level != "off" else 0),
            "finish_reason": "stop", "hit_budget": False, "hit_cap": False,
            "source_model": "ornith9b", "sample": 0,
            "chat_template_kwargs": {"enable_thinking": level != "off"}, **extra}


def test_selection_regrades_and_keeps_shortest_natural_correct_trace_per_level():
    # A stale or forged grade cannot admit a wrong answer; cut traces cannot win by length.
    rows = [trace(lv) for lv in ("off", "low", "medium", "high")]
    rows += [trace("low", tokens=20), trace("low", tokens=15, hit_budget=True),
             trace("high", answer="6 V", tokens=15, grade={"detail": {"pass": True}}),
             trace("medium", tokens=15, finish_reason="length")]
    selected, stats = traces.select_traces([item()], rows, [])
    assert len(selected) == 4
    low = next(r for r in selected if r["level"] == "low")
    assert low["trace"]["completion_tokens"] == 20
    assert low["messages"][-1] == {"role": "assistant", "content": "5 V",
                                   "reasoning_content": "Use the supplied context."}
    assert stats["rejected"]["cut_or_incomplete"] == 2
    assert stats["rejected"]["incorrect_or_ungraded"] == 1


def test_selection_refuses_eval_ids_and_close_rewordings_before_grading():
    for held in [item("train-1", "A completely different question."),
                 item("eval-1", "What is the voltage supplied by the source?")]:
        with pytest.raises(ValueError, match="eval overlap"):
            traces.select_traces([item()], [trace(lv) for lv in traces.LEVELS], [held])


def test_semantic_overlap_detects_paraphrase_without_shared_words():
    train = item("train-1", "Why does an unconnected input drift?")
    held = item("eval-1", "Explain the floating pin's unpredictable readings.")
    # A CPU encoder is an external dependency. Hand-specified vectors isolate the admission rule.
    encoder = lambda texts: [[1.0, 0.0], [0.99, 0.01]]
    with pytest.raises(ValueError, match="semantic.*eval overlap"):
        traces.check_disjoint([train], [held], semantic_encoder=encoder)


def test_selection_requires_all_levels_and_excludes_missing_counts_or_thinking():
    rows = [trace(lv) for lv in traces.LEVELS]
    rows[1]["reasoning_tokens"] = None
    with pytest.raises(ValueError, match="one or more reasoning levels"):
        traces.select_traces([item()], rows, [])
    rows[1] = trace("low", reasoning_text="")
    with pytest.raises(ValueError, match="one or more reasoning levels"):
        traces.select_traces([item()], rows, [])


def test_balancing_is_deterministic_and_does_not_duplicate_scarce_levels():
    items = [item(), item("train-2", "How much resistance limits current?")]
    rows = [trace(lv) for lv in traces.LEVELS]
    rows += [trace("off", question_id="train-2")]
    selected, stats = traces.select_traces(items, rows, [], seed=42)
    assert stats["levels"] == {"off": 1, "low": 1, "medium": 1, "high": 1}
    assert selected == traces.select_traces(items, rows, [], seed=42)[0]


def test_collection_covers_all_levels_and_rejects_server_budget_cuts(tmp_path):
    bodies = []

    def server(body):
        bodies.append(body)
        thinking = body["chat_template_kwargs"]["enable_thinking"]
        return {"choices": [{"finish_reason": "stop", "message": {
            "content": "5 V", "reasoning_content": "Use context." if thinking else None}}],
            "usage": {"completion_tokens": 15 if thinking else 5,
                      "completion_tokens_details": {"reasoning_tokens": 10 if thinking else 0}}}

    out = tmp_path / "samples.jsonl"
    stats = traces.collect_samples([item()], model="ornith9b", served_model="test-9b", out=out,
                                   budgets={"ornith9b": {"p25": 10, "median": 25}},
                                   samples=2, request=server)
    assert stats["n_written"] == 8
    assert {b["chat_template_kwargs"]["enable_thinking"] for b in bodies} == {False, True}
    assert bodies[2]["thinking_token_budget"] == 10
    records = traces.read_jsonl(out)
    assert records[2]["hit_budget"] is True
    assert not traces.natural_trace(records[2])
    assert traces.collect_samples([item()], model="ornith9b", served_model="test-9b", out=out,
                                  budgets={"ornith9b": {"p25": 10, "median": 25}},
                                  samples=2, request=server)["n_written"] == 0
    assert len(bodies) == 8


def test_collection_uses_27b_effort_and_refuses_changed_resume_inputs(tmp_path):
    out = tmp_path / "samples.jsonl"
    bodies = []

    def server(body):
        bodies.append(body)
        return {"choices": [{"finish_reason": "length", "message": {"content": "unfinished"}}],
                "usage": {"completion_tokens": 100}}

    traces.collect_samples([item()], model="swift27b", served_model="teacher-27b", out=out,
                          budgets={}, samples=1, request=server)
    assert bodies[-1]["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
    with pytest.raises(ValueError, match="resume"):
        traces.collect_samples([item(question="Changed question")], model="swift27b",
                              served_model="teacher-27b", out=out, budgets={}, samples=1, request=server)


def test_selection_refuses_stale_prompt_provenance():
    rows = [trace(lv) for lv in traces.LEVELS]
    rows[0]["prompt_messages"] = [{"role": "user", "content": "A different question"}]
    with pytest.raises(ValueError, match="different prompt"):
        traces.select_traces([item()], rows, [])


def test_natural_completion_requires_level_controls_and_separate_reasoning():
    assert not traces.natural_trace(trace("off", chat_template_kwargs={"enable_thinking": True}))
    assert not traces.natural_trace(trace("low", answer="<think>unfinished reasoning"))
    assert not traces.natural_trace(trace("low", thinking_token_budget=10, hit_budget=False))
