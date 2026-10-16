from sweep.client import RECORD_FIELDS, split_sampling, to_record

BASE = {"config_id": "ornith9b-bf16-base.high.mtp1", "question_id": "q", "kind": "eval", "level": "high",
        "mechanism": "budget", "budget_tokens": None, "cap_tokens": 4096, "temperature": 0.0, "seed": 0,
        "concurrency": 8, "_limit_tokens": 4096}


def res(think):
    return {"ttft_s": 0.12345, "ttfa_s": 3.0, "total_s": 9.0, "reasoning_tokens": think, "answer_tokens": 10,
            "finish_reason": "stop", "answer_text": "a", "reasoning_text": "r", "error": ""}


def test_record_has_contract_fields_and_cap_flags():
    r = to_record(BASE, res(4096), max_tokens=6144)
    for f in RECORD_FIELDS:
        assert f in r
    assert r["hit_cap"] and r["hit_budget"] and r["ttft_s"] == 0.1235 and r["tool_calls"] == []
    assert "_limit_tokens" not in r
    assert not to_record(BASE, res(1000), max_tokens=6144)["hit_cap"]
    low = dict(BASE, level="low", budget_tokens=300, _limit_tokens=300)
    r = to_record(low, res(300), max_tokens=6144)
    assert r["hit_budget"] and not r["hit_cap"]
    off = dict(BASE, level="off", mechanism="off", cap_tokens=None, _limit_tokens=None)
    assert not to_record(off, res(0), max_tokens=6144)["hit_cap"]


def test_split_sampling():
    native, extra = split_sampling({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0})
    assert native == {"temperature": 1.0, "top_p": 0.95} and extra == {"top_k": 20, "min_p": 0.0}


def test_tool_call_kwargs_split():
    from sweep.run_eval import tool_call_kwargs

    async def fake(client, model, messages, extra_body, session, max_rounds=6, *, max_tokens=4096,
                   temperature=0.0, seed=None, tool_choice="auto"):
        pass
    kw, body = tool_call_kwargs(fake, 6144, {"temperature": 1.0, "top_k": 20}, 2, {"thinking_token_budget": 4096})
    assert kw == {"max_tokens": 6144, "seed": 2, "temperature": 1.0}
    assert body == {"thinking_token_budget": 4096, "top_k": 20}


def test_incomplete_stream_does_not_count_as_success():
    import asyncio
    from types import SimpleNamespace as NS
    from sweep.client import stream_chat
    class Client:
        def __init__(self):
            self.chat = NS(completions=NS(create=self.create))
        async def create(self, **kwargs):
            async def stream():
                yield NS(usage=None, choices=[NS(index=0, delta=NS(content='47 ms', model_extra={}), finish_reason=None)])
            return stream()
    result = asyncio.run(stream_chat(Client(), 'm', [], max_tokens=100))
    assert result['error']
    assert result['answer_text'] == '47 ms'


def test_best_of_three_selects_majority_without_using_reference_answer():
    import asyncio
    from types import SimpleNamespace as NS
    from sweep.client import stream_chat
    answers = ['Final answer: 4 V', 'Final answer: 5 V', r'After checking, \boxed{5000\,\mathrm{mV}}']
    class Client:
        def __init__(self):
            self.chat = NS(completions=NS(create=self.create))
        async def create(self, **kwargs):
            async def stream():
                for i, answer in enumerate(answers):
                    yield NS(usage=None, choices=[NS(index=i, delta=NS(content=answer,
                        reasoning_content=f'reasoning {i}', model_extra={}), finish_reason='length' if i == 0 else 'stop')])
                yield NS(choices=[], usage=NS(prompt_tokens=50, completion_tokens=150,
                    completion_tokens_details=NS(reasoning_tokens=90)))
            return stream()
    result = asyncio.run(stream_chat(Client(), 'm', [], max_tokens=100, n=3))
    assert not result['error']
    assert result['answer_text'] == 'Final answer: 5 V'
    assert result['reasoning_text'] == 'reasoning 1' and result['finish_reason'] == 'stop'
    assert result['reasoning_tokens'] == 90 and result['answer_tokens'] == 60
    assert result['vote']['selected_index'] == 1 and result['vote']['counts'] == [1, 2, 2]
    record = to_record(BASE, result, max_tokens=100, n_samples=3)
    assert record['vote']['selected_index'] == 1
    from sweep.grade import grade_records
    item = {'id': 'q', 'grading': {'type': 'numeric', 'value': 5, 'unit': 'V'}}
    assert grade_records([record], {'q': item})[0]['score'] == 1


def test_vote_ties_choose_first_and_prose_is_not_reduced_to_one_number():
    from sweep.voting import select_answer
    result = select_answer([{'answer_text': x} for x in ['Use 5 V.', 'Avoid 5 V.', 'Avoid 5 V.']])
    assert result['selected_index'] == 1 and result['counts'] == [1, 2, 2]
    tie = select_answer([{'answer_text': x} for x in ['5 V', '5 A', '5 Vpp']])
    assert tie['selected_index'] == 0 and tie['counts'] == [1, 1, 1]
    final_line = select_answer([{'answer_text': x} for x in ['wrong\n\nAnswer: no', 'First reasoning\nYES.', 'Other reasoning\nyes']])
    assert final_line['selected_index'] == 1 and final_line['counts'] == [1, 2, 2]
