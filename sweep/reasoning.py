"""Reasoning levels -> per-request OpenAI `extra_body` (sweep/CONTRACTS.md, plan "Reasoning levels").

  model     off                    low                  medium                high
  swift27b  enable_thinking false  effort "low"         effort "medium"       effort "xhigh" (default)
  ornith9b  enable_thinking false  budget = pilot p25   budget = pilot median cap only
  q36a3b    enable_thinking false  budget = pilot p25   budget = pilot median cap only

Every thinking level also carries the cap (4,096 thinking tokens; 8,192 with the cap8k option)
as vLLM 0.30's per-request `thinking_token_budget`. A budget level sends min(budget, cap).

All field names and values live in the tables below so they can be changed in one place once
Phase 0 confirms them. Budgets come from results/budgets.json:
  {model: {"p25": int, "median": int, "source_run": str}}
"""
from __future__ import annotations

import json
from pathlib import Path

from sweep.registry import LEVELS, MODELS

DEFAULT_CAP = 4096
CAP8K = 8192
BUDGETS_PATH = Path(__file__).resolve().parent.parent / "results" / "budgets.json"

# ---- the one table to edit ------------------------------------------------------------------
TEMPLATE_KWARGS_FIELD = "chat_template_kwargs"     # extra_body key for chat-template variables
THINKING_SWITCH = "enable_thinking"                # chat-template variable: thinking on/off
EFFORT_FIELD = "reasoning_effort"                  # chat-template variable for effort models
EFFORT_VALUES = {"low": "low", "medium": "medium", "high": "xhigh"}
BUDGET_FIELD = "thinking_token_budget"             # vLLM SamplingParams field (top level of body)
BUDGET_LEVELS = {"low": "p25", "medium": "median", "high": None}   # None = cap only
SEND_THINKING_ON = True     # also send enable_thinking: true on thinking levels (template default)
# ----------------------------------------------------------------------------------------------


def mechanism(model: str, level: str) -> str:
    """off | effort | budget: what controls this level (each frontier point is labelled with it)."""
    _check(model, level)
    return "off" if level == "off" else MODELS[model].mechanism


def budget_tokens(model: str, level: str, budgets: dict | None, cap: int = DEFAULT_CAP) -> int | None:
    """The thinking-token limit actually sent for this level (None when thinking is off).
    Budget levels send min(budget, cap); effort levels and "high" send the cap."""
    mech = mechanism(model, level)
    if mech == "off":
        return None
    if mech == "budget" and BUDGET_LEVELS[level] is not None:
        stat = BUDGET_LEVELS[level]
        try:
            b = int((budgets or {})[model][stat])
        except (KeyError, TypeError, ValueError):
            raise KeyError(f"no {stat} budget for {model!r} in budgets.json; run the pilot first "
                           f"(run_eval --kind pilot on {model}'s base checkpoint)") from None
        return min(max(b, 1), cap)
    return cap


def request_extras(model: str, level: str, budgets: dict | None, cap: int = DEFAULT_CAP) -> dict:
    """OpenAI `extra_body` for one request at this reasoning level."""
    mech = mechanism(model, level)
    if mech == "off":
        return {TEMPLATE_KWARGS_FIELD: {THINKING_SWITCH: False}}
    kwargs = {THINKING_SWITCH: True} if SEND_THINKING_ON else {}
    if mech == "effort":
        kwargs[EFFORT_FIELD] = EFFORT_VALUES[level]
    body = {BUDGET_FIELD: budget_tokens(model, level, budgets, cap)}
    if kwargs:
        body[TEMPLATE_KWARGS_FIELD] = kwargs
    return body


def describe(model: str, level: str, budgets: dict | None, cap: int = DEFAULT_CAP) -> dict:
    """Record fields for this level: mechanism, budget_tokens (budget levels only), cap_tokens."""
    mech = mechanism(model, level)
    limit = budget_tokens(model, level, budgets, cap)
    is_budget = mech == "budget" and BUDGET_LEVELS.get(level) is not None
    return {"mechanism": mech, "budget_tokens": limit if is_budget else None,
            "cap_tokens": cap if mech != "off" else None}


def load_budgets(path: Path | str | None = None) -> dict:
    p = Path(path) if path else BUDGETS_PATH
    return json.loads(p.read_text()) if p.exists() else {}


def _check(model: str, level: str) -> None:
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; known: {sorted(MODELS)}")
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; known: {LEVELS}")
