"""
Chat page for Adaptive-RAG V2.

Changes from V1:
- Import path: uses utils.api_client (not streamlit_app.utils.api_client)
- Auth: session_id from st.session_state (not jwt_token)
- Shows route, sources, latency from the extended API response
- document_upload_rag passes session_id for ownership tagging
"""

import streamlit as st

from utils.api_client import delete_document, document_upload_rag, list_documents, query_backend

st.set_page_config(
    page_title="Adaptive-RAG — Chat",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"Get help": None, "Report a Bug": None, "About": None},
)

# Guard: redirect to home if session not started
if "session_id" not in st.session_state:
    st.warning("No session found. Please start a session first.")
    if st.button("Go to Home"):
        st.switch_page("home.py")
    st.stop()

session_id: str = st.session_state["session_id"]

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
col_title, col_logout = st.columns([10, 2])
with col_title:
    st.title("Adaptive-RAG Chat")
    st.caption(f"Session: `{session_id}`")
with col_logout:
    st.write("")
    if st.button("End Session", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.switch_page("home.py")

# ---------------------------------------------------------------------------
# Sidebar — document management
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Documents")

    # Upload new document
    uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
    if uploaded_file:
        file_description = st.text_input(
            "Document description (required)",
            max_chars=300,
            placeholder="E.g. LangGraph tutorial with workflow examples",
        )
        if file_description:
            file_key = f"{uploaded_file.name}::{file_description}"
            if "uploaded_files" not in st.session_state:
                st.session_state.uploaded_files = {}
            if file_key not in st.session_state.uploaded_files:
                with st.spinner(f"Uploading {uploaded_file.name}…"):
                    result = document_upload_rag(uploaded_file, file_description, session_id)
                if result["success"]:
                    st.success(
                        f"Uploaded: {uploaded_file.name} "
                        f"({result.get('chunk_count', '?')} chunks)"
                    )
                    st.session_state.uploaded_files[file_key] = result.get("doc_id")
                else:
                    st.error(f"Upload failed: {result.get('error', 'unknown error')}")
            else:
                st.info(f"Already uploaded: {uploaded_file.name}")
        else:
            st.warning("Add a description before uploading.")

    st.divider()

    # List & delete documents
    st.subheader("Uploaded Documents")
    if st.button("Refresh document list"):
        st.session_state["doc_list"] = list_documents(session_id)

    if "doc_list" not in st.session_state:
        st.session_state["doc_list"] = list_documents(session_id)

    docs = st.session_state.get("doc_list", [])
    if docs:
        for doc in docs:
            col_name, col_del = st.columns([3, 1])
            with col_name:
                st.markdown(
                    f"**{doc.get('filename', 'unknown')}**  \n"
                    f"{doc.get('chunk_count', '?')} chunks"
                )
            with col_del:
                if st.button("Delete", key=f"del_{doc['doc_id']}"):
                    if delete_document(doc["doc_id"], session_id):
                        st.success("Deleted.")
                        st.session_state["doc_list"] = list_documents(session_id)
                        st.rerun()
                    else:
                        st.error("Delete failed.")
    else:
        st.info("No documents uploaded yet.")

# ---------------------------------------------------------------------------
# Chat interface
# ---------------------------------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display existing history
for entry in st.session_state.chat_history:
    with st.chat_message(entry["role"]):
        st.write(entry["content"])
        if entry.get("sources"):
            with st.expander("Sources"):
                for src in entry["sources"]:
                    st.markdown(
                        f"- **{src.get('filename', '?')}** "
                        f"(page {src.get('page', '?')})"
                    )
        if entry.get("meta"):
            with st.expander("Details"):
                m = entry["meta"]
                st.markdown(
                    f"Route: `{m.get('route', '?')}` | "
                    f"Latency: {m.get('latency_ms', '?')} ms | "
                    f"Nodes: `{'→'.join(m.get('node_trace', []))}`"
                )

# User input
user_input = st.chat_input("Ask a question about your documents or anything else…")
if user_input:
    # Display user message immediately
    with st.chat_message("user"):
        st.write(user_input)
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    # Call backend
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            result = query_backend(user_input, session_id)

        answer = result.get("content", "No response received.")
        st.write(answer)

        sources = result.get("sources", [])
        if sources:
            with st.expander("Sources"):
                for src in sources:
                    st.markdown(
                        f"- **{src.get('filename', '?')}** "
                        f"(page {src.get('page', '?')})"
                    )

        meta = {
            "route": result.get("route", ""),
            "latency_ms": result.get("latency_ms", ""),
            "node_trace": result.get("node_trace", []),
        }
        if any(meta.values()):
            with st.expander("Details"):
                st.markdown(
                    f"Route: `{meta['route']}` | "
                    f"Latency: {meta['latency_ms']} ms | "
                    f"Nodes: `{'→'.join(meta['node_trace'])}`"
                )

    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "meta": meta,
        }
    )
