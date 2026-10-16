import json

import pytest

from sweep import reasoning
from sweep.reasoning import describe, request_extras

BUDGETS = {"ornith9b": {"p25": 180, "median": 320, "source_run": "x"},
           "q36a3b": {"p25": 900, "median": 5000, "source_run": "y"}}


def test_off_is_template_switch_for_every_model():
    for m in ("swift27b", "ornith9b", "q36a3b"):
        assert request_extras(m, "off", {}) == {"chat_template_kwargs": {"enable_thinking": False}}
        assert describe(m, "off", {}) == {"mechanism": "off", "budget_tokens": None, "cap_tokens": None}


@pytest.mark.parametrize("level,effort", [("low", "low"), ("medium", "medium"), ("high", "xhigh")])
def test_swift27b_effort_levels_carry_the_cap(level, effort):
    e = request_extras("swift27b", level, None)
    assert e["chat_template_kwargs"]["reasoning_effort"] == effort
    assert e["chat_template_kwargs"]["enable_thinking"] is True
    assert e["thinking_token_budget"] == 4096
    assert request_extras("swift27b", level, None, cap=8192)["thinking_token_budget"] == 8192
    assert describe("swift27b", level, None) == {"mechanism": "effort", "budget_tokens": None, "cap_tokens": 4096}


@pytest.mark.parametrize("model", ["ornith9b", "q36a3b"])
def test_budget_models(model):
    b = BUDGETS[model]
    low = request_extras(model, "low", BUDGETS)
    med = request_extras(model, "medium", BUDGETS)
    high = request_extras(model, "high", BUDGETS)
    assert low["thinking_token_budget"] == min(b["p25"], 4096)
    assert med["thinking_token_budget"] == min(b["median"], 4096)   # q36a3b's 5000 is clipped to the cap
    assert high["thinking_token_budget"] == 4096
    for e in (low, med, high):
        assert "reasoning_effort" not in e.get("chat_template_kwargs", {})
    assert describe(model, "low", BUDGETS)["budget_tokens"] == min(b["p25"], 4096)
    assert describe(model, "high", BUDGETS) == {"mechanism": "budget", "budget_tokens": None, "cap_tokens": 4096}


def test_cap8k_raises_only_the_cap():
    assert request_extras("ornith9b", "high", BUDGETS, cap=8192)["thinking_token_budget"] == 8192
    assert request_extras("ornith9b", "low", BUDGETS, cap=8192)["thinking_token_budget"] == 180


def test_missing_budgets_fail_for_low_medium_only():
    with pytest.raises(KeyError):
        request_extras("ornith9b", "low", {})
    with pytest.raises(KeyError):
        request_extras("q36a3b", "medium", None)
    assert request_extras("ornith9b", "high", {})["thinking_token_budget"] == 4096


def test_bad_names():
    with pytest.raises(ValueError):
        request_extras("gpt", "low", BUDGETS)
    with pytest.raises(ValueError):
        request_extras("ornith9b", "xhigh", BUDGETS)


def test_table_is_the_single_source(monkeypatch):
    monkeypatch.setitem(reasoning.EFFORT_VALUES, "high", "high")
    monkeypatch.setattr(reasoning, "BUDGET_FIELD", "max_thinking_tokens")
    e = request_extras("swift27b", "high", None)
    assert e["chat_template_kwargs"]["reasoning_effort"] == "high"
    assert e["max_thinking_tokens"] == 4096 and "thinking_token_budget" not in e


def test_load_budgets(tmp_path):
    assert reasoning.load_budgets(tmp_path / "none.json") == {}
    p = tmp_path / "b.json"
    p.write_text(json.dumps(BUDGETS))
    assert reasoning.load_budgets(p)["ornith9b"]["median"] == 320
