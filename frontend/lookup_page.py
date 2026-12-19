"""Shared rendering for the arXiv / YouTube lookup pages. The search runs when the page is opened."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
import api  # noqa: E402


def _back(label: str):
    try:
        st.page_link("app.py", label=label, icon="📄")
    except Exception:          # page not registered (e.g. this page was run on its own)
        st.caption(label)


def render(source: str, heading: str, card):
    st.title(heading)
    paper = st.session_state.get("paper")
    if not paper:
        st.warning("No paper loaded.")
        _back("← Upload a paper")
        st.stop()
    _back(f"← Back to “{paper['title']}”")

    cache = st.session_state.setdefault("lookups", {})
    key = (source, paper["id"])
    refresh = st.button("🔄 Search again")
    if key not in cache or refresh:
        with st.spinner("Searching…"):
            try:
                cache[key] = api.lookup(source, paper["id"], refresh=refresh)
            except api.APIError as e:
                st.error(str(e))
                st.stop()
    data = cache[key]

    with st.expander(f"Search queries used ({len(data['queries'])})"):
        for q in data["queries"]:
            st.markdown(f"- `{q['query']}` · quality {q['quality']:.2f}")
    if not data["results"]:
        st.info("No results found.")
    for item in data["results"]:
        with st.container(border=True):
            card(item)
            st.caption(f"Found by {item['hits']} of {len(data['queries'])} queries")
