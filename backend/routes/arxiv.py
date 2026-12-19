from fastapi import APIRouter, HTTPException

from backend.mcp_clients.arxiv_client import ArxivClient
from backend.services.lookup import run_lookup

router = APIRouter(prefix="/arxiv", tags=["arxiv"])
client = ArxivClient()


@router.get("/{paper_id}")
async def lookup(paper_id: str, top_k: int = 5, refresh: bool = False):
    """Triggered on demand: run every FIS-selected query, aggregate, and cache the result."""
    try:
        out = await run_lookup("arxiv", client, paper_id, top_k, refresh)
    except ValueError as e:
        raise HTTPException(409, str(e))
    except Exception as e:
        raise HTTPException(502, f"arxiv MCP server error: {e}")
    if out is None:
        raise HTTPException(404, "Paper not found")
    return out
