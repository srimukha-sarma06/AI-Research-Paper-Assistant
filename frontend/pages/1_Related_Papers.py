import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lookup_page import render  # noqa: E402

st.set_page_config(page_title="Related papers", page_icon="🔎", layout="wide")


def card(p):
    st.subheader(p["title"])
    st.caption(f"{', '.join(p['authors'][:4])}{' …' if len(p['authors']) > 4 else ''} · {p['published'][:10]}")
    st.write(p["abstract"][:500] + ("…" if len(p["abstract"]) > 500 else ""))
    st.link_button("Open on arXiv", p["url"])


render("arxiv", "🔎 Related papers (arXiv)", card)
