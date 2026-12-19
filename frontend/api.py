"""Thin HTTP client for the FastAPI backend."""
import os

import httpx

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8001")


class APIError(Exception):
    pass


def _request(method: str, path: str, timeout: float = 60, **kwargs) -> dict:
    try:
        r = httpx.request(method, f"{BACKEND_URL}{path}", timeout=timeout, **kwargs)
    except httpx.HTTPError as e:
        raise APIError(f"Cannot reach the backend at {BACKEND_URL}: {e}") from e
    if r.status_code >= 400:
        detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
        raise APIError(f"{r.status_code}: {detail}")
    return r.json()


def upload(filename: str, data: bytes) -> dict:
    return _request("POST", "/summary/upload", timeout=300, files={"file": (filename, data, "application/pdf")})


def get_summary(paper_id: str) -> dict:
    return _request("GET", f"/summary/{paper_id}")


def ask_async(paper_id: str, question: str) -> dict:
    """Queue a question. Returns at once; the answer is produced by the backend and read via history()."""
    return _request("POST", f"/query/{paper_id}", params={"wait": "false"}, json={"question": question})


def history(paper_id: str) -> list[dict]:
    """Questions and answers for a paper, newest first."""
    return _request("GET", f"/query/{paper_id}/history")


def lookup(source: str, paper_id: str, refresh: bool = False) -> dict:
    """source: 'arxiv' or 'youtube'. Only called when the user opens the lookup page."""
    return _request("GET", f"/{source}/{paper_id}", timeout=120, params={"refresh": refresh})


def health() -> bool:
    try:
        return httpx.get(f"{BACKEND_URL}/health", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False
