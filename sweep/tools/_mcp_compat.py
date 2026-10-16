"""Small shims so the tools work on both mcp 1.x (FastMCP) and mcp 2.x (MCPServer).

rowdy's serving venv ships mcp 2.2.0; older notes say 1.14. Only the server class, the tool
error type and a few camelCase/snake_case field names differ between the two.
"""
from __future__ import annotations

from typing import Any


def server_classes() -> tuple[type, type]:
    """(server class, ToolError class) for the installed mcp version."""
    try:  # mcp >= 2
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
        return MCPServer, ToolError
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP
        from mcp.server.fastmcp.exceptions import ToolError
        return FastMCP, ToolError


def make_server(name: str, instructions: str, lifespan=None) -> Any:
    """A stdio MCP server that only logs warnings (INFO would log every request to stderr)."""
    server_cls, _ = server_classes()
    kw: dict[str, Any] = {"instructions": instructions, "log_level": "WARNING"}
    if lifespan is not None:
        kw["lifespan"] = lifespan
    return server_cls(name, **kw)


def error_result(message: str) -> Any:
    """A CallToolResult with is_error=True whose text is exactly `message`.

    Returned (not raised) from a tool function: raising ToolError would make the server prefix
    "Error executing tool <name>: " to the text the model reads.
    """
    from mcp.types import CallToolResult, TextContent
    content = [TextContent(type="text", text=message)]
    try:
        return CallToolResult(content=content, is_error=True)
    except Exception:  # noqa: BLE001 - mcp 1.x field name
        return CallToolResult(content=content, isError=True)


def field(obj: Any, *names: str, default: Any = None) -> Any:
    """First attribute present on obj among names (v2 snake_case first, then v1 camelCase)."""
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            return v
    return default
