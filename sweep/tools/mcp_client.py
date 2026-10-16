"""Generic MCP client: every tool the sweep uses is reached through this one class.

`MCPToolbox` starts the stdio servers listed in servers.json, lists their tools, converts the
MCP tool schemas to OpenAI `tools` definitions, routes each call by tool name and logs it as
{tool, args, rtt_s, ok, result}. Adding or swapping a tool means editing servers.json only.

servers.json:
    {"call_timeout_s": 30,
     "servers": [{"name": "calculator", "command": "python",
                  "args": ["-m", "sweep.tools.calculator_server"], "env": {}, "cwd": null,
                  "enabled": true}, ...]}
"python" as the command means the interpreter running the harness (the serving venv); a
relative cwd is resolved against the repo root, which is also the default cwd.

Usage:
    async with MCPToolbox() as tb:
        tools = tb.openai_tools()                    # pass as `tools=` to chat.completions
        text, entry = await tb.call("calculate", {"expression": "2*pi"})
"""
from __future__ import annotations

import asyncio
import copy
import json
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from sweep.tools._mcp_compat import field

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[1]
DEFAULT_CONFIG = TOOLS_DIR / "servers.json"
RESULT_LOG_CHARS = 2000


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    cfg = json.loads(Path(path).read_text())
    names = [s["name"] for s in cfg.get("servers", [])]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate server names in {path}: {names}")
    return cfg


def clean_schema(schema: Any) -> Any:
    """Drop JSON-schema noise that only costs prompt tokens ($schema, auto-generated titles).

    `title` is removed where it annotates a schema, never where it is a property name.
    """
    if isinstance(schema, list):
        return [clean_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for k, v in schema.items():
        if k in ("$schema", "title"):
            continue
        if k in ("properties", "$defs", "definitions", "patternProperties") and isinstance(v, dict):
            out[k] = {name: clean_schema(sub) for name, sub in v.items()}
        else:
            out[k] = clean_schema(v)
    return out


def mcp_tool_to_openai(tool: Any) -> dict:
    """One MCP `Tool` -> one OpenAI chat-completions `tools` entry."""
    schema = field(tool, "input_schema", "inputSchema", default=None) or {}
    params = clean_schema(copy.deepcopy(schema))
    params.setdefault("type", "object")
    params.setdefault("properties", {})
    fn = {"name": tool.name, "description": (tool.description or "").strip(), "parameters": params}
    return {"type": "function", "function": fn}


def result_text(result: Any) -> str:
    """Concatenate the text blocks of a CallToolResult; note any non-text blocks."""
    parts = []
    for block in field(result, "content", default=[]) or []:
        btype = getattr(block, "type", None)
        if btype == "text":
            parts.append(block.text)
        else:
            parts.append(f"[{btype or 'non-text'} content omitted]")
    return "\n".join(parts)


class MCPToolbox:
    """Starts the configured MCP servers and routes tool calls to them by name.

    Open and close it in the same asyncio task (use `async with`). Calls from many concurrent
    tasks are fine: each server session multiplexes requests.
    """

    def __init__(self, config: str | Path | dict = DEFAULT_CONFIG, *,
                 only: list[str] | None = None, call_timeout_s: float | None = None,
                 errlog=None) -> None:
        self.cfg = config if isinstance(config, dict) else load_config(config)
        self.only = set(only) if only else None
        self.call_timeout_s = float(call_timeout_s or self.cfg.get("call_timeout_s", 30))
        self.errlog = errlog or sys.stderr
        self.sessions: dict[str, Any] = {}      # server name -> ClientSession
        self.routes: dict[str, str] = {}        # tool name -> server name
        self.tools: list[Any] = []              # MCP Tool objects, config order
        self.log: list[dict] = []               # every call made through this toolbox
        self._stack: AsyncExitStack | None = None
        self._openai_tools: list[dict] = []

    def server_specs(self) -> list[dict]:
        specs = []
        for s in self.cfg.get("servers", []):
            if not s.get("enabled", True) or (self.only and s["name"] not in self.only):
                continue
            specs.append(s)
        return specs

    @staticmethod
    def stdio_params(spec: dict):
        from mcp import StdioServerParameters
        cmd = spec["command"]
        if cmd in ("python", "python3"):
            cmd = sys.executable
        cwd = Path(spec["cwd"]) if spec.get("cwd") else REPO_ROOT
        if not cwd.is_absolute():
            cwd = REPO_ROOT / cwd
        args = [str(a).replace("{repo}", str(REPO_ROOT)) for a in spec.get("args", [])]
        env = {k: str(v) for k, v in (spec.get("env") or {}).items()}
        return StdioServerParameters(command=cmd, args=args, env=env or None, cwd=str(cwd))

    async def start(self) -> "MCPToolbox":
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client
        self._stack = AsyncExitStack()
        try:
            for spec in self.server_specs():
                read, write = await self._stack.enter_async_context(
                    stdio_client(self.stdio_params(spec), errlog=self.errlog))
                session = await self._stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                listed = await session.list_tools()
                self.sessions[spec["name"]] = session
                for tool in listed.tools:
                    if tool.name in self.routes:
                        raise ValueError(f"tool {tool.name!r} is offered by both "
                                         f"{self.routes[tool.name]!r} and {spec['name']!r}")
                    self.routes[tool.name] = spec["name"]
                    self.tools.append(tool)
        except BaseException:
            await self.aclose()
            raise
        self._openai_tools = [mcp_tool_to_openai(t) for t in self.tools]
        return self

    async def aclose(self) -> None:
        if self._stack is not None:
            stack, self._stack = self._stack, None
            await stack.aclose()

    async def __aenter__(self) -> "MCPToolbox":
        return await self.start()

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    def openai_tools(self) -> list[dict]:
        """OpenAI `tools` list; the same object for every request (same tool list everywhere)."""
        return self._openai_tools

    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]

    async def call(self, name: str, args: dict | str | None) -> tuple[str, dict]:
        """Run one tool call; returns (result text for the model, log entry).

        Never raises for tool-side problems: they come back as ok=False with an error text the
        model can read. The log entry is {tool, args, rtt_s, ok, result (first 2000 chars)}."""
        t0 = time.perf_counter()
        ok, text = False, ""
        parsed: Any = args
        if isinstance(args, str):
            try:
                parsed = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError as e:
                text = f"Error: the tool arguments are not valid JSON ({e.msg}); send a JSON object."
                parsed = args
        if parsed is None:
            parsed = {}
        if not text:
            if not isinstance(parsed, dict):
                text = "Error: the tool arguments must be a JSON object."
            elif name not in self.routes:
                text = (f"Error: unknown tool '{name}'. Available tools: "
                        + ", ".join(self.tool_names) + ".")
            else:
                try:
                    res = await asyncio.wait_for(
                        self.sessions[self.routes[name]].call_tool(name, parsed),
                        self.call_timeout_s)
                    text = result_text(res)
                    ok = not bool(field(res, "is_error", "isError", default=False))
                except asyncio.TimeoutError:
                    text = f"Error: the tool did not answer within {self.call_timeout_s:g} s."
                except Exception as e:  # noqa: BLE001 - transport errors become tool errors
                    text = f"Error: tool call failed ({type(e).__name__}: {e})"
        entry = {"tool": name, "args": parsed, "rtt_s": round(time.perf_counter() - t0, 6),
                 "ok": ok, "result": text[:RESULT_LOG_CHARS]}
        self.log.append(entry)
        return text, dict(entry)
