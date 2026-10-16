"""Tool loop against a scripted fake OpenAI streaming client and a fake toolbox."""
import asyncio
import copy
import json
import unittest
from types import SimpleNamespace as NS

from sweep.tools.loop import run_with_tools


def chunk(reasoning=None, content=None, tool_calls=None, finish=None):
    delta = NS(content=content, reasoning=reasoning, tool_calls=tool_calls, model_extra={})
    return NS(choices=[NS(delta=delta, finish_reason=finish)], usage=None)


def usage_chunk(completion, reasoning, prompt=100):
    return NS(choices=[], usage=NS(completion_tokens=completion, prompt_tokens=prompt,
                                   completion_tokens_details=NS(reasoning_tokens=reasoning)))


def tc(index, id=None, name=None, args=None):
    return NS(index=index, id=id, type="function" if id else None,
              function=NS(name=name, arguments=args))


class FakeStream:
    def __init__(self, chunks, delay=0.0):
        self.chunks, self.delay = list(chunks), delay

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.chunks:
            raise StopAsyncIteration
        await asyncio.sleep(self.delay)
        return self.chunks.pop(0)


class FakeClient:
    def __init__(self, scripts, fail_on=None):
        self.scripts, self.requests, self.fail_on = list(scripts), [], fail_on
        self.chat = NS(completions=NS(create=self.create))

    async def create(self, **kw):
        self.requests.append(copy.deepcopy(kw))
        if self.fail_on is not None and len(self.requests) == self.fail_on:
            raise RuntimeError("server went away")
        return FakeStream(self.scripts.pop(0), delay=0.001)


class FakeToolbox:
    def __init__(self, delay=0.05):
        self.delay, self.calls = delay, []

    def openai_tools(self):
        return [{"type": "function", "function": {"name": "calculate", "description": "d",
                                                  "parameters": {"type": "object"}}}]

    async def call(self, name, args):
        await asyncio.sleep(self.delay)
        args = json.loads(args) if isinstance(args, str) else args
        self.calls.append((name, args))
        text = "6" if name == "calculate" else "Error: unknown tool"
        return text, {"tool": name, "args": args, "rtt_s": self.delay, "ok": name == "calculate",
                      "result": text}


TOOL_ROUND = [chunk(reasoning="I should "), chunk(reasoning="compute."),
              chunk(content="Let me compute."),
              chunk(tool_calls=[tc(0, "c1", "calculate", '{"expr')]),
              chunk(tool_calls=[tc(0, None, None, 'ession": "2*3"}')]),
              chunk(finish="tool_calls"), usage_chunk(40, 10)]
ANSWER_ROUND = [chunk(reasoning="Got 6."), chunk(content="Final answer: "), chunk(content="6"),
                chunk(finish="stop"), usage_chunk(20, 5, prompt=200)]
MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "2*3?"}]


class LoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_rounds(self):
        client, tb = FakeClient([TOOL_ROUND, ANSWER_ROUND]), FakeToolbox()
        extra = {"chat_template_kwargs": {"enable_thinking": True}, "thinking_token_budget": 64}
        extra_copy = copy.deepcopy(extra)
        rec = await run_with_tools(client, "m", MSGS, extra, tb, max_tokens=1000, seed=0)
        self.assertIsNone(rec["error"])
        self.assertEqual(rec["answer_text"], "Final answer: 6")
        self.assertEqual(rec["reasoning_text"], "I should compute.\n\nGot 6.")
        self.assertEqual(rec["finish_reason"], "stop")
        self.assertFalse(rec["hit_cap"])
        self.assertEqual(rec["n_rounds"], 2)
        self.assertEqual(rec["reasoning_tokens"], 15)
        self.assertEqual(rec["answer_tokens"], 45)
        self.assertEqual(rec["prompt_tokens"], 300)
        self.assertEqual([(c["tool"], c["args"], c["ok"]) for c in rec["tool_calls"]],
                         [("calculate", {"expression": "2*3"}, True)])
        self.assertGreaterEqual(rec["tool_time_s"], 0.05)
        self.assertLess(rec["ttft_s"], rec["ttfa_s"])
        self.assertGreater(rec["ttfa_s"], rec["tool_time_s"])     # answer comes after the tool
        self.assertGreaterEqual(rec["total_s"], rec["ttfa_s"])
        self.assertEqual(extra, extra_copy)                         # passed through unchanged
        self.assertEqual(MSGS[-1], {"role": "user", "content": "2*3?"})  # caller's list untouched
        r1, r2 = client.requests
        for r in (r1, r2):
            self.assertEqual(r["extra_body"]["chat_template_kwargs"], extra_copy["chat_template_kwargs"])
            self.assertEqual(r["tools"], tb.openai_tools())
            self.assertEqual((r["temperature"], r["seed"], r["stream"]), (0.0, 0, True))
        self.assertEqual(r1["max_tokens"], 1000)
        self.assertEqual(r2["extra_body"]["thinking_token_budget"], 54)
        self.assertEqual(r2["max_tokens"], 960)                     # budget spans the loop
        self.assertEqual(r2["messages"][:2], MSGS)
        asst, tool = r2["messages"][2], r2["messages"][3]
        self.assertEqual(asst["role"], "assistant")
        self.assertEqual(asst["reasoning"], "I should compute.")   # interleaved thinking
        self.assertEqual(asst["tool_calls"], [{"id": "c1", "type": "function", "function": {
            "name": "calculate", "arguments": '{"expression": "2*3"}'}}])
        self.assertEqual(tool, {"role": "tool", "tool_call_id": "c1", "content": "6"})
        self.assertEqual(rec["rounds"][0]["content"], "Let me compute.")

    async def test_parallel_calls_in_one_round(self):
        two = [chunk(tool_calls=[tc(0, "a", "calculate", '{"expression": "1"}')]),
               chunk(tool_calls=[tc(1, "b", "calculate", '{"expression": "2"}')]),
               chunk(finish="tool_calls"), usage_chunk(30, 0)]
        client, tb = FakeClient([two, ANSWER_ROUND]), FakeToolbox(delay=0.2)
        rec = await run_with_tools(client, "m", MSGS, None, tb)
        self.assertEqual(len(rec["tool_calls"]), 2)
        self.assertLess(rec["tool_time_s"], 0.35)                  # ran concurrently
        msgs = client.requests[1]["messages"]
        self.assertEqual([m["role"] for m in msgs[2:]], ["assistant", "tool", "tool"])
        self.assertEqual([m["tool_call_id"] for m in msgs[3:]], ["a", "b"])
        self.assertNotIn("extra_body", client.requests[0])

    async def test_round_cap(self):
        client = FakeClient([TOOL_ROUND] * 3)
        rec = await run_with_tools(client, "m", MSGS, None, FakeToolbox(0), max_rounds=3)
        self.assertEqual(rec["finish_reason"], "max_rounds")
        self.assertEqual(len(rec["tool_calls"]), 3)
        self.assertEqual(rec["answer_text"], "")
        self.assertIsNone(rec["ttfa_s"])

    async def test_token_budget(self):
        client = FakeClient([TOOL_ROUND, ANSWER_ROUND])
        rec = await run_with_tools(client, "m", MSGS, None, FakeToolbox(0), max_tokens=40)
        self.assertEqual(rec["finish_reason"], "length")
        self.assertTrue(rec["hit_cap"])
        self.assertEqual(len(client.requests), 1)

    async def test_error_is_recorded(self):
        client = FakeClient([TOOL_ROUND, ANSWER_ROUND], fail_on=2)
        rec = await run_with_tools(client, "m", MSGS, None, FakeToolbox(0))
        self.assertEqual(rec["error"], "RuntimeError: server went away")
        self.assertEqual(rec["finish_reason"], "error")
        self.assertEqual(len(rec["tool_calls"]), 1)

    async def test_no_tool_answer_and_markup_flag(self):
        raw = [chunk(content="<tool_call>\n<function=calculate>"), chunk(finish="stop"),
               usage_chunk(10, 0)]
        rec = await run_with_tools(FakeClient([raw]), "m", MSGS, None, FakeToolbox(0))
        self.assertTrue(rec["unparsed_tool_markup"])
        self.assertEqual(rec["tool_calls"], [])
        self.assertEqual(rec["tool_time_s"], 0)


class IncompleteLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_without_finish_is_an_error(self):
        rec = await run_with_tools(FakeClient([[chunk(content='partial')]]), 'm', MSGS, None, FakeToolbox(0))
        self.assertTrue(rec['error'])

    async def test_round_limit_without_an_answer_is_an_error(self):
        rec = await run_with_tools(FakeClient([TOOL_ROUND]), 'm', MSGS, None, FakeToolbox(0), max_rounds=1)
        self.assertEqual(rec['finish_reason'], 'max_rounds')
        self.assertTrue(rec['error'])


class GlobalThinkingBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_budget_decreases_and_disables_reasoning_once_spent(self):
        last_tool = [chunk(tool_calls=[tc(0, 'c2', 'calculate', '{"expression":"2"}')]),
                     chunk(reasoning='Last thought.'), chunk(finish='tool_calls'), usage_chunk(20, 5)]
        final = [chunk(content='6'), chunk(finish='stop'), usage_chunk(1, 0)]
        client = FakeClient([TOOL_ROUND, last_tool, final])
        extras = {'thinking_token_budget': 15, 'chat_template_kwargs': {'enable_thinking': True}}
        result = await run_with_tools(client, 'm', MSGS, extras, FakeToolbox(0))
        self.assertIsNone(result['error'])
        self.assertEqual(result['reasoning_tokens'], 15)
        self.assertEqual(client.requests[1]['extra_body']['thinking_token_budget'], 5)
        self.assertFalse(client.requests[2]['extra_body']['chat_template_kwargs']['enable_thinking'])
        self.assertEqual(extras['thinking_token_budget'], 15)

    async def test_missing_reasoning_usage_still_reduces_next_budget(self):
        first = TOOL_ROUND[:-1] + [usage_chunk(40, None)]
        client = FakeClient([first, ANSWER_ROUND])
        result = await run_with_tools(client, 'm', MSGS, {'thinking_token_budget': 10}, FakeToolbox(0))
        self.assertEqual(client.requests[1]['extra_body']['thinking_token_budget'], 8)
        self.assertEqual(result['reasoning_tokens'], 7)


    async def test_server_overrunning_thinking_budget_is_a_recorded_failure(self):
        client = FakeClient([TOOL_ROUND])
        result = await run_with_tools(client, 'm', MSGS, {'thinking_token_budget': 5}, FakeToolbox(0))
        self.assertIn('thinking_budget_exceeded', result['error'])
        self.assertEqual(len(client.requests), 1)


if __name__ == "__main__":
    unittest.main()
