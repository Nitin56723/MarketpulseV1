"""
MarketPulse API Package.
FastAPI REST backend and Model Context Protocol (MCP) server.
"""

from marketpulse.api.app import app, create_app
from marketpulse.api.mcp_server import handle_tool_call, run_mcp_server

__all__ = [
    "app",
    "create_app",
    "run_mcp_server",
    "handle_tool_call",
]
