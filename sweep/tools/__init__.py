"""Tools for the sweep, reached only through MCP (see README.md).

    from sweep.tools import MCPToolbox, run_with_tools

Imports are lazy so the MCP server processes (python -m sweep.tools.<server>) stay light.
"""
__all__ = ["MCPToolbox", "run_with_tools"]


def __getattr__(name):
    if name == "run_with_tools":
        from sweep.tools.loop import run_with_tools
        return run_with_tools
    if name == "MCPToolbox":
        from sweep.tools.mcp_client import MCPToolbox
        return MCPToolbox
    raise AttributeError(name)
