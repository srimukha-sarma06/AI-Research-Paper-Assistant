"""MCP server: arXiv search. Run with `python mcp_servers/search_arxiv.py`."""
import arxiv
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

mcp = MCPServer("Arxiv-Search")


@mcp.tool(name="search_arxiv", description="Search arXiv for papers matching a keyword query")
def search_arxiv(query: str, max_papers: int = 5) -> dict:
    if not 1 <= max_papers <= 10:
        raise ValueError("max_papers must be between 1 and 10")

    search = arxiv.Search(
        query=query,
        max_results=max_papers,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    try:
        papers = [
            {
                "title": r.title,
                "abstract": r.summary,
                "authors": [a.name for a in r.authors],
                "published": r.published.isoformat(),
                "url": r.entry_id,
            }
            for r in arxiv.Client().results(search)
        ]
    except Exception as e:      # arxiv raises HTTPError / UnexpectedEmptyPageError on rate limits and outages
        raise ToolError(f"arXiv search failed: {type(e).__name__}: {str(e)[:150]}")
    return {"papers": papers}


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="127.0.0.1", port=8080)
