"""Generic MCP client: schema conversion, config handling and routing through real servers."""
import json
import unittest
from types import SimpleNamespace

from sweep.tools.mcp_client import (DEFAULT_CONFIG, MCPToolbox, clean_schema, load_config,
                                    mcp_tool_to_openai)


class SchemaConversion(unittest.TestCase):
    def test_clean_schema_keeps_property_named_title(self):
        schema = {"$schema": "x", "title": "fooArguments", "type": "object",
                  "properties": {"title": {"title": "Title", "type": "string"},
                                 "n": {"title": "N", "type": "integer", "description": "d"}},
                  "required": ["title"]}
        self.assertEqual(clean_schema(schema), {
            "type": "object",
            "properties": {"title": {"type": "string"},
                           "n": {"type": "integer", "description": "d"}},
            "required": ["title"]})

    def test_mcp_tool_to_openai(self):
        for attr in ("input_schema", "inputSchema"):  # mcp 2.x and 1.x field names
            tool = SimpleNamespace(name="calculate", description=" Do math. ",
                                   **{attr: {"type": "object", "title": "t",
                                             "properties": {"expression": {"type": "string"}},
                                             "required": ["expression"]}})
            self.assertEqual(mcp_tool_to_openai(tool), {
                "type": "function",
                "function": {"name": "calculate", "description": "Do math.",
                             "parameters": {"type": "object",
                                            "properties": {"expression": {"type": "string"}},
                                            "required": ["expression"]}}})
        bare = SimpleNamespace(name="ping", description=None, input_schema=None)
        self.assertEqual(mcp_tool_to_openai(bare)["function"]["parameters"],
                         {"type": "object", "properties": {}})

    def test_config(self):
        cfg = load_config(DEFAULT_CONFIG)
        self.assertEqual([s["name"] for s in cfg["servers"]], ["calculator", "python_sympy"])
        tb = MCPToolbox(cfg, only=["calculator"])
        self.assertEqual([s["name"] for s in tb.server_specs()], ["calculator"])
        p = MCPToolbox.stdio_params(cfg["servers"][0])
        self.assertTrue(p.command.endswith("python") or "python" in p.command)


class Routing(unittest.IsolatedAsyncioTestCase):
    async def test_routes_and_logs(self):
        async with MCPToolbox() as tb:
            self.assertEqual(tb.tool_names, ["calculate", "run_python"])
            tools = tb.openai_tools()
            self.assertEqual([t["function"]["name"] for t in tools], ["calculate", "run_python"])
            for t in tools:
                params = t["function"]["parameters"]
                self.assertEqual(params["type"], "object")
                self.assertNotIn("title", params)
                self.assertTrue(t["function"]["description"])
                json.dumps(t)
            self.assertEqual(tools[0]["function"]["parameters"]["required"], ["expression"])
            self.assertEqual(tools[1]["function"]["parameters"]["required"], ["code"])

            text, e = await tb.call("calculate", {"expression": "2*3"})
            self.assertEqual((text, e["ok"], e["tool"], e["args"]), ("6", True, "calculate",
                                                                     {"expression": "2*3"}))
            self.assertGreater(e["rtt_s"], 0)
            text, e = await tb.call("calculate", '{"expression": "1/0"}')  # JSON string args
            self.assertFalse(e["ok"])
            self.assertEqual(text, "Error: division by zero")
            text, e = await tb.call("run_python", {"code": "x = Symbol('x'); print(expand((x+1)**2))"})
            self.assertTrue(e["ok"], text)
            self.assertEqual(text, "x**2 + 2*x + 1")
            text, e = await tb.call("run_python", {"code": "import os"})
            self.assertFalse(e["ok"])
            self.assertTrue(text.startswith("Error: SandboxError: import of 'os'"), text)
            text, e = await tb.call("nope", {})
            self.assertFalse(e["ok"])
            self.assertIn("Available tools: calculate, run_python", text)
            text, e = await tb.call("calculate", "{not json")
            self.assertFalse(e["ok"])
            self.assertIn("not valid JSON", text)
            text, e = await tb.call("calculate", {"wrong": "2"})
            self.assertFalse(e["ok"])
            self.assertEqual(len(tb.log), 7)
            self.assertEqual(set(tb.log[0]), {"tool", "args", "rtt_s", "ok", "result"})

    async def test_same_call_same_result_across_sessions(self):
        calls = [("calculate", {"expression": "R = 4.7e3; C = 22e-6; R*C*ln(4)"}),
                 ("run_python", {"code": "s = symbols('s'); print(inverse_laplace_transform("
                                         "1/(s*(s+2)), s, Symbol('t', positive=True)))"})]
        outs = []
        for _ in range(2):
            async with MCPToolbox() as tb:
                outs.append([(await tb.call(n, a))[0] for n, a in calls])
        self.assertEqual(outs[0], outs[1])

    async def test_duplicate_tool_names_rejected(self):
        cfg = load_config(DEFAULT_CONFIG)
        calc = cfg["servers"][0]
        cfg = {"servers": [calc, dict(calc, name="calculator2")]}
        with self.assertRaises(ValueError):
            async with MCPToolbox(cfg):
                pass

    async def test_swap_by_config_only(self):
        cfg = load_config(DEFAULT_CONFIG)
        async with MCPToolbox({"servers": [cfg["servers"][1]]}) as tb:
            self.assertEqual(tb.tool_names, ["run_python"])


if __name__ == "__main__":
    unittest.main()
