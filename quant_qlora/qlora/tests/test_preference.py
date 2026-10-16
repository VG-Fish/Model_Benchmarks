"""Preference pairs favor correctness first, then shorter complete reasoning."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import preference
from test_traces import item, trace


def test_pairs_prefer_correctness_then_shorter_correct_completions():
    rows = [trace(lv) for lv in preference.LEVELS]
    rows += [trace(lv, answer="6 V", tokens=15) for lv in preference.LEVELS]
    rows += [trace("high", tokens=120), trace("low", tokens=11, hit_cap=True)]
    pairs, stats = preference.build_pairs([item()], rows, [])
    assert len(pairs) == 4
    assert all(p["chosen"]["content"] == "5 V" and p["rejected"]["content"] == "6 V" for p in pairs)
    assert all(p["basis"] == "correctness" for p in pairs)
    assert stats["levels"] == {"off": 1, "low": 1, "medium": 1, "high": 1}
    # With no wrong answer, a much longer correct sample is a useful length preference.
    length_pairs, _ = preference.build_pairs([item()], [trace(lv) for lv in preference.LEVELS]
                                             + [trace(lv, tokens=90, reasoning_text="A longer checked derivation." if lv != "off" else "",
                                                      answer_text="Final answer: 5 V") for lv in preference.LEVELS], [])
    assert all(p["basis"] == "shorter_correct" for p in length_pairs)
    assert all(p["chosen_trace"]["answer_tokens"] < p["rejected_trace"]["answer_tokens"] for p in length_pairs)


def test_pair_validation_refuses_forged_winner_or_changed_question():
    rows = [trace(lv) for lv in preference.LEVELS] + [trace(lv, answer="6 V") for lv in preference.LEVELS]
    pairs, _ = preference.build_pairs([item()], rows, [])
    pairs[0]["chosen"]["content"] = "6 V"
    with pytest.raises(ValueError, match="chosen"):
        preference.validate_pairs(pairs, [item()], [])


def test_reference_subtraction_sets_the_dpo_margin():
    assert preference.preference_margin(-5.0, -8.0, -5.0, -8.0, beta=0.1) == 0.0
    assert preference.preference_margin(-3.0, -8.0, -5.0, -8.0, beta=0.5) == 1.0


def test_identical_completions_cannot_create_a_length_preference():
    rows = [trace(level) for level in preference.LEVELS] + [trace(level, tokens=90) for level in preference.LEVELS]
    with pytest.raises(ValueError, match="one or more reasoning levels"):
        preference.build_pairs([item()], rows, [])


def test_pair_preflight_rejects_identical_completions_with_different_reported_lengths():
    rows = [trace(level) for level in preference.LEVELS] + [trace(level, answer="6 V") for level in preference.LEVELS]
    pairs, _ = preference.build_pairs([item()], rows, [])
    for pair in pairs:
        pair["basis"] = "shorter_correct"
        pair["rejected_trace"] = trace(pair["level"], tokens=90)
        pair["rejected"] = preference.assistant(pair["rejected_trace"])
    with pytest.raises(ValueError, match="identical"):
        preference.validate_pairs(pairs, [item()], [])
