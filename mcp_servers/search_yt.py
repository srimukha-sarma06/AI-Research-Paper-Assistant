"""MCP server: YouTube search. Run with `python mcp_servers/search_yt.py`."""
import logging
import os

import httpx
from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

load_dotenv()
logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx logs full request URLs at INFO
YT_API_KEY = os.environ.get("YT_API_KEY", "").strip()
if not YT_API_KEY:      # fail at startup, not on the first search
    raise SystemExit("YT_API_KEY is missing or empty. Put your YouTube Data API key in .env (YT_API_KEY=...) and restart.")
SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"

mcp = MCPServer("YT-Search")


@mcp.tool(name="search_yt", description="Search YouTube for videos matching a keyword query")
def search_yt(query: str, max_vids: int = 5) -> dict:
    if not 1 <= max_vids <= 10:
        raise ValueError("max_vids must be between 1 and 10")
    try:
        resp = httpx.get(
            SEARCH_URL,
            params={"part": "snippet", "q": query, "type": "video", "maxResults": max_vids,
                    "order": "relevance", "safeSearch": "moderate"},
            headers={"x-goog-api-key": YT_API_KEY},  # header, not query string, so it never appears in URLs/logs
            timeout=15,
        )
        resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        # tool errors are shown to the caller only if they are ToolError; never include the key
        try:
            err = e.response.json()["error"]
            reason = f"{err.get('status', '')}: {err.get('message', '')}"
        except Exception:
            reason = e.response.text[:200]
        raise ToolError(f"YouTube API returned {e.response.status_code} ({reason}). Check YT_API_KEY and its API restrictions.")
    except httpx.HTTPError as e:
        raise ToolError(f"Could not reach the YouTube API: {type(e).__name__}")

    results = [
        {
            "title": item["snippet"]["title"],
            "channel": item["snippet"]["channelTitle"],
            "description": item["snippet"]["description"],
            "video_id": item["id"]["videoId"],
            "url": f"https://www.youtube.com/watch?v={item['id']['videoId']}",
        }
        for item in resp.json().get("items", [])
    ]
    return {"results": results}


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="127.0.0.1", port=8000)
