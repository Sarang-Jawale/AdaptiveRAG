"""
Home / session-entry page for Adaptive-RAG V2.

No username/password login.  The user enters or accepts a session ID,
which is used as both their chat-history key and Qdrant document-ownership
key (user_id).  A random UUID is pre-filled so it is usable out-of-the-box.
"""

import uuid
import logging

import streamlit as st

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Adaptive-RAG — Start Session", page_icon="🔍")

st.title("Adaptive-RAG V2")
st.caption("Document-aware chat · Adaptive routing · Session-isolated retrieval")

st.markdown("---")

# Pre-fill a UUID so users can start immediately
default_session_id = st.session_state.get("session_id", str(uuid.uuid4()))

with st.form("session_form"):
    session_id = st.text_input(
        "Session ID",
        value=default_session_id,
        help=(
            "Your session ID scopes all uploaded documents and chat history. "
            "Use the same ID across browser tabs to share context."
        ),
    )
    submitted = st.form_submit_button("Start Session", use_container_width=True)

if submitted:
    session_id = session_id.strip()
    if not session_id:
        st.error("Session ID cannot be empty.")
    else:
        st.session_state["session_id"] = session_id
        st.session_state["chat_history"] = []
        st.session_state["uploaded_files"] = {}
        logger.info("Session started: %s", session_id)
        st.success(f"Session started: `{session_id}`")
        st.switch_page("pages/chat.py")

st.markdown("---")
st.markdown(
    """
    **How it works**

    1. Enter any string as your Session ID (a UUID is pre-filled).
    2. Upload PDF or TXT documents in the chat sidebar.
    3. Ask questions — the system adaptively routes to:
       - **Index search** — retrieves from your uploaded documents
       - **Web search** — uses Tavily for live web results
       - **General LLM** — direct GPT-4o response for factual/general queries
    """
)
