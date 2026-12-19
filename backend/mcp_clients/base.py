"""Thin MCP client (mcp 2.x): connects to a streamable-http MCP server and calls one tool.

No LLM involved; the caller supplies the tool arguments directly.
"""
import asyncio
import json

from mcp.client import Client


class MCPToolClient:
    tool_name: str
    items_key: str     # key in the tool result holding the list of items
    id_key: str        # field uniquely identifying an item (for de-duplication)
    arg_name: str      # name of the "how many results" tool argument

    def __init__(self, url: str):
        self.url = url

    async def call(self, **arguments) -> dict:
        async with Client(self.url) as client:
            result = await client.call_tool(self.tool_name, arguments)

        if result.is_error:
            text = " ".join(getattr(b, "text", "") for b in result.content)
            raise RuntimeError(f"MCP tool '{self.tool_name}' failed: {text}")
        if result.structured_content is not None:
            return result.structured_content
        return json.loads(result.content[0].text)

    async def search_queries(self, queries: list[dict], top_k: int = 5) -> list[dict]:
        """Run every query (`{"query": str, "score": float}`) with a top-k search, then aggregate.

        Items are de-duplicated by `id_key`. Ranking: number of queries that returned the item,
        then the sum of those queries' FIS quality scores.
        """
        responses = await asyncio.gather(
            *(self.call(query=q["query"], **{self.arg_name: top_k}) for q in queries),
            return_exceptions=True,
        )
        if all(isinstance(r, Exception) for r in responses):
            raise responses[0]
        merged: dict[str, dict] = {}
        for q, resp in zip(queries, responses):
            if isinstance(resp, Exception):          # one failed query should not sink the lookup
                continue
            for item in resp[self.items_key]:
                entry = merged.setdefault(item[self.id_key], {**item, "hits": 0, "score": 0.0, "matched_queries": []})
                entry["hits"] += 1
                entry["score"] = round(entry["score"] + q["score"], 4)
                entry["matched_queries"].append(q["query"])
        return sorted(merged.values(), key=lambda x: (-x["hits"], -x["score"]))
