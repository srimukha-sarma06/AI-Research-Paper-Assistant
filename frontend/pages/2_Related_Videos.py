import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lookup_page import render  # noqa: E402

st.set_page_config(page_title="Related videos", page_icon="▶️", layout="wide")


def card(v):
    left, right = st.columns([1, 2])
    with left:
        st.video(v["url"])
    with right:
        st.subheader(v["title"])
        st.caption(v["channel"])
        st.write(v["description"][:300])
        st.link_button("Open on YouTube", v["url"])


render("youtube", "▶️ Related videos (YouTube)", card)
