import os

from .base import MCPToolClient


class ArxivClient(MCPToolClient):
    tool_name, items_key, id_key, arg_name = "search_arxiv", "papers", "url", "max_papers"

    def __init__(self, url: str | None = None):
        super().__init__(url or os.getenv("ARXIV_MCP_URL", "http://127.0.0.1:8080/mcp"))
