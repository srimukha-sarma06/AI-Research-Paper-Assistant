import os

from .base import MCPToolClient


class YTClient(MCPToolClient):
    tool_name, items_key, id_key, arg_name = "search_yt", "results", "video_id", "max_vids"

    def __init__(self, url: str | None = None):
        super().__init__(url or os.getenv("YT_MCP_URL", "http://127.0.0.1:8000/mcp"))
