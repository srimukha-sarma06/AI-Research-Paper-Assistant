"""Streamlit entry point: upload a paper, read the summary, ask questions.

Run from the project root:  streamlit run frontend/app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
import api  # noqa: E402

st.set_page_config(page_title="AI Research Paper Assistant", page_icon="📄", layout="wide")
st.session_state.setdefault("paper", None)      # {"id", "title", "filename", "sections"}
st.session_state.setdefault("uploaded_key", None)

# restore the paper after a browser refresh (the id lives in the URL)
if st.session_state.paper is None and (pid := st.query_params.get("paper")):
    try:
        info = api.get_summary(pid)
        st.session_state.paper = {"id": pid, "title": info["title"], "filename": info["filename"], "sections": []}
    except api.APIError:
        st.query_params.clear()

st.title("📄 AI Research Paper Assistant")

with st.sidebar:
    st.header("Paper")
    upload = st.file_uploader("Upload a research paper (PDF)", type="pdf")
    if upload is not None:
        key = (upload.name, upload.size)
        if st.session_state.uploaded_key != key:          # new file: ingest once, not on every rerun
            with st.spinner("Parsing and indexing the paper…"):
                try:
                    info = api.upload(upload.name, upload.getvalue())
                except api.APIError as e:
                    st.error(str(e))
                    st.stop()
            st.session_state.update(uploaded_key=key, _summary_polling=True, _qa_pending=False,
                                    paper={"id": info["paper_id"], "title": info["title"],
                                           "filename": info["filename"], "sections": info["sections"]})
            st.query_params["paper"] = info["paper_id"]
    paper = st.session_state.paper
    if paper:
        st.success(f"**{paper['title']}**")
        st.caption(paper["filename"] + (f" · sections: {', '.join(paper['sections'])}" if paper["sections"] else ""))
        st.divider()
        st.subheader("Look up related content")
        st.caption("Searches run only when you click.")
        if st.button("🔎 Related papers (arXiv)", use_container_width=True):
            st.switch_page("pages/1_Related_Papers.py")
        if st.button("▶️ Related videos (YouTube)", use_container_width=True):
            st.switch_page("pages/2_Related_Videos.py")
    if not api.health():
        st.error(f"Backend unreachable at {api.BACKEND_URL}")

paper = st.session_state.paper
if not paper:
    st.info("Upload a paper in the sidebar to get an instant summary and ask questions about it.")
    st.stop()

summary_tab, chat_tab = st.tabs(["Summary", "Ask questions"])


def _render_summary():
    try:
        data = api.get_summary(paper["id"])
    except api.APIError as e:
        st.error(str(e))
        return
    if data["status"] == "pending":
        st.info("Generating the summary… you can already ask questions in the next tab.")
    elif data["status"] == "failed":
        st.error(f"Summary failed: {data['error']}")
        st.caption("Questions still work; the paper was indexed.")
    else:
        for name, text in data["summary"]["sections"].items():
            st.subheader(name)
            st.markdown(text)
    if data["status"] != "pending" and st.session_state.get("_summary_polling"):
        st.session_state["_summary_polling"] = False
        st.rerun()                                        # drop the polling fragment once finished or failed


with summary_tab:
    # poll every 2s while pending, then stop (no polling once the summary is ready)
    st.fragment(_render_summary, run_every=2 if st.session_state.get("_summary_polling", True) else None)()

def _render_chat():
    """Chat comes from the saved history, so it survives page switches and refreshes, and answers that finish
    while you are on another page are waiting here when you come back."""
    try:
        items = list(reversed(api.history(paper["id"])))       # oldest first
    except api.APIError as e:
        st.error(str(e))
        return
    pending = any(i["status"] == "pending" for i in items)
    if not items:
        st.caption("Ask something about this paper. Use \"quotes\" for exact phrases.")
    for i in items:
        with st.chat_message("user"):
            st.markdown(i["question"])
        with st.chat_message("assistant"):
            if i["status"] == "pending":
                st.markdown("⏳ Working on it… you can leave this page; the answer will be here when you return.")
            elif i["status"] == "failed":
                st.error(i["error"] or "The answer failed.")
            else:
                st.markdown(i["answer"])
                if i["sources"]:
                    with st.expander(f"Sources ({len(i['sources'])})"):
                        for s_ in i["sources"]:
                            st.markdown(f"**[{s_['n']}] {s_['section']} · p.{s_['page']}**")
                            st.caption(s_["text"])
    was_pending = st.session_state.get("_qa_pending", False)
    st.session_state["_qa_pending"] = pending
    if was_pending and not pending:
        st.rerun()                                              # finished: drop the polling fragment


with chat_tab:
    # one cheap read decides whether to poll (also covers coming back to a still-running question)
    try:
        st.session_state["_qa_pending"] = any(i["status"] == "pending" for i in api.history(paper["id"]))
    except api.APIError:
        pass
    st.fragment(_render_chat, run_every=2 if st.session_state.get("_qa_pending") else None)()
    if question := st.chat_input("Ask something about this paper"):
        try:
            api.ask_async(paper["id"], question)
            st.session_state["_qa_pending"] = True
        except api.APIError as e:
            st.error(str(e))
        st.rerun()
