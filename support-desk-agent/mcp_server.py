"""
OPTIONAL: the same tools as an MCP server (stdio).

Use it to test the tools in the MCP Inspector, or to plug them into any
MCP-compatible app:
    npx @modelcontextprotocol/inspector python mcp_server.py

Needs:  pip install mcp      (and Ollama running, for search_policy)

Notes:
  - stdout is the protocol channel, so nothing here may print to stdout.
  - issue_refund here NEVER approves refunds over $200: those need a human,
    and this server has no human in the loop, so it refuses them.
"""

from typing import Literal

from mcp.server.fastmcp import FastMCP

import rag
import tools

mcp = FastMCP("support-desk")


def ensure_index():
    # Built on first use, so the server starts instantly
    if tools._index is None:
        tools.set_index(rag.PolicyIndex(rag.DEFAULT_FOLDER))


@mcp.tool()
def search_policy(query: str) -> dict:
    """Search the store's policy documents (refunds, shipping, warranty) and return the most relevant passages with their source file names."""
    ensure_index()
    return tools.search_policy(query)


@mcp.tool()
def get_order(order_id: int) -> dict:
    """Look up an order by its number. Returns the item, price, delivery status, days since delivery, and any delay information."""
    return tools.get_order(order_id)


@mcp.tool()
def issue_refund(order_id: int, amount: float, reason: Literal["damaged", "wrong_item"]) -> dict:
    """Refund a delivered order to the original payment method. Only for damaged or wrong items. Refunds over $200 are refused here and need a human."""
    result = tools.issue_refund(order_id, amount, reason, approved=False)
    if result.get("needs_approval"):
        return {"error": f"Refunds over ${tools.APPROVAL_LIMIT} need human approval and cannot be issued through this tool."}
    return result


if __name__ == "__main__":
    mcp.run(transport="stdio")
