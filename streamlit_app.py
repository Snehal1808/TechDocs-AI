from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Ensure imports work when Streamlit's entrypoint is app/streamlit_app.py.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import GROQ_MODEL, RAW_DIR, PROCESSED_DIR
from app.core.generation import answer_question
from app.core.indexing import build_index, read_corpus
from app.core.ingestion import load_pdf, make_chunks
from app.core.retrieval import retrieve

st.set_page_config(
    page_title="TechDocs AI | Engineering Knowledge Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme / small helpers ----------
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1450px;}
      .hero {padding: 1.25rem 1.4rem; border: 1px solid rgba(128,128,128,.25);
             border-radius: 16px; margin-bottom: 1rem;}
      .hero h1 {margin: 0 0 .25rem 0; font-size: 2rem;}
      .hero p {margin: 0; opacity: .78;}
      .small-muted {font-size: .85rem; opacity: .72;}
      div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.2);
          padding: .8rem; border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def get_secret(name: str, default: str = "") -> str:
    """Read Streamlit Cloud secrets first, then environment variables."""
    try:
        value = st.secrets.get(name, None)
        if value is not None and str(value).strip():
            return str(value).strip()
    except Exception:
        pass
    import os
    return os.getenv(name, default).strip()


def has_index() -> bool:
    from app.core.config import INDEX_PATH, CHUNKS_PATH, BM25_PATH
    return INDEX_PATH.exists() and CHUNKS_PATH.exists() and BM25_PATH.exists()


def render_sources(passages: list[dict[str, Any]]) -> None:
    if not passages:
        st.info("No passages were retrieved. Try a more specific question or index additional PDFs.")
        return
    for i, passage in enumerate(passages, start=1):
        source = passage.get("source", "Unknown document")
        page = passage.get("page", "?")
        with st.expander(f"{i}. {source} · page {page}", expanded=(i == 1)):
            st.write(passage.get("text", ""))
            st.caption(f"Chunk ID: {passage.get('chunk_id', 'n/a')}")


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 📘 TechDocs AI")
    st.caption("Engineering documentation RAG prototype")
    st.divider()
    st.markdown("### Answer generation")
    default_key = get_secret("GROQ_API_KEY")
    api_key = st.text_input(
        "Groq API key",
        value=default_key,
        type="password",
        help="On Streamlit Community Cloud, configure this under App → Settings → Secrets.",
    )
    model_name = st.text_input("Groq model", value=get_secret("GROQ_MODEL", GROQ_MODEL))
    st.divider()
    st.markdown("### Retrieval settings")
    chunk_size = st.slider("Chunk size (characters)", 500, 1800, 1100, 100)
    overlap = st.slider("Chunk overlap", 50, 400, 180, 10)
    top_k = st.slider("Evidence passages", 2, 10, 5)
    use_reranker = st.toggle("Cross-encoder reranking", value=True)
    st.divider()
    st.caption("Prototype note: Community Cloud's local filesystem is temporary. Re-index documents after an app restart unless you add persistent storage.")

# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
      <h1>Engineering Knowledge, Made Searchable.</h1>
      <p>Upload technical PDFs, retrieve evidence with hybrid search, and ask grounded questions with page-level citations.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

chunks_now = read_corpus()
col_a, col_b, col_c = st.columns(3)
col_a.metric("Indexed passages", f"{len(chunks_now):,}")
col_b.metric("Knowledge base", "Ready" if has_index() else "Not built")
col_c.metric("Embedding model", "Fine-tuned" if (PROJECT_ROOT / "models" / "fine_tuned_embedder").exists() else "MiniLM baseline")

upload_tab, ask_tab, inspect_tab, eval_tab = st.tabs(
    ["① Upload & Index", "② Ask Documents", "③ Knowledge Base", "④ Evaluate Retrieval"]
)

# ---------- Upload and index ----------
with upload_tab:
    st.subheader("Build your engineering knowledge base")
    st.write("Upload selectable-text PDF manuals, maintenance guides, technical reports, or lecture notes.")
    uploads = st.file_uploader(
        "Select PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploads",
        help="Scanned PDFs need OCR before this prototype can extract their text.",
    )
    if uploads:
        st.caption(f"{len(uploads)} PDF file(s) selected · {sum(f.size for f in uploads) / (1024 * 1024):.1f} MB total")

    build_clicked = st.button(
        "Build / Rebuild Knowledge Base",
        type="primary",
        disabled=not uploads,
        use_container_width=False,
    )
    if build_clicked:
        collected_chunks: list[dict[str, Any]] = []
        report_rows: list[dict[str, Any]] = []
        progress = st.progress(0, text="Starting PDF extraction...")
        errors: list[str] = []
        for idx, uploaded in enumerate(uploads, start=1):
            safe_name = Path(uploaded.name).name
            try:
                # Temporary upload copy: do not write user PDFs into the Git repository.
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                    tmp.write(uploaded.getvalue())
                    temp_path = Path(tmp.name)
                try:
                    pages = load_pdf(temp_path)
                finally:
                    temp_path.unlink(missing_ok=True)
                file_chunks = make_chunks(pages, safe_name, chunk_size=chunk_size, overlap=overlap)
                collected_chunks.extend(file_chunks)
                report_rows.append({
                    "file": safe_name,
                    "pages_with_text": len(pages),
                    "chunks": len(file_chunks),
                    "characters_extracted": sum(len(p["text"]) for p in pages),
                })
                if not pages:
                    errors.append(f"{safe_name}: no selectable text found; it may be scanned or image-only.")
            except Exception as exc:
                errors.append(f"{safe_name}: {exc}")
            progress.progress(idx / len(uploads), text=f"Processed {idx}/{len(uploads)} PDF(s)")

        if collected_chunks:
            try:
                with st.spinner("Creating embeddings and building FAISS + BM25 indexes..."):
                    total = build_index(collected_chunks)
                st.success(f"Knowledge base built: {total:,} chunks from {len(report_rows)} PDF(s).")
                st.session_state["last_ingestion_report"] = report_rows
                st.rerun()
            except Exception as exc:
                st.error(f"Index creation failed: {exc}")
        else:
            st.error("No usable text was extracted, so an index could not be built.")
        for message in errors:
            st.warning(message)

    if "last_ingestion_report" in st.session_state:
        report_df = pd.DataFrame(st.session_state["last_ingestion_report"])
        st.markdown("#### Latest ingestion report")
        st.dataframe(report_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download ingestion report (CSV)",
            report_df.to_csv(index=False).encode("utf-8"),
            file_name="techdocs_ingestion_report.csv",
            mime="text/csv",
        )

    st.info("This prototype extracts selectable PDF text. OCR, scanned-document processing, and table reconstruction are not included.")

# ---------- Ask documents ----------
with ask_tab:
    st.subheader("Ask a question across your documents")
    if not has_index():
        st.warning("Build a knowledge base in the Upload & Index tab before asking questions.")
    question = st.text_area(
        "Engineering question",
        placeholder="Example: What inspection criteria are specified for the hydraulic system?",
        height=105,
        key="question_input",
    )
    ask_clicked = st.button(
        "Search evidence and generate answer",
        type="primary",
        disabled=(not question.strip() or not has_index()),
    )
    if ask_clicked:
        try:
            with st.spinner("Retrieving relevant passages..."):
                evidence = retrieve(question.strip(), top_k=top_k, use_reranker=use_reranker)
            st.session_state["latest_question"] = question.strip()
            st.session_state["latest_evidence"] = evidence
            if not evidence:
                st.warning("No relevant passages were found in the current knowledge base.")
            elif not api_key:
                st.warning("Evidence was retrieved, but a Groq API key is required to generate an answer. Add it in the sidebar or Streamlit Secrets.")
            else:
                with st.spinner("Generating a document-grounded answer..."):
                    response = answer_question(
                        question.strip(), evidence, api_key=api_key, model_name=model_name
                    )
                st.session_state["latest_answer"] = response
        except Exception as exc:
            st.error(f"Question processing failed: {exc}")
            st.caption("Check that the knowledge base exists, dependencies installed correctly, and the Groq key/model are valid.")

    if st.session_state.get("latest_answer"):
        st.markdown("### Answer")
        st.markdown(st.session_state["latest_answer"])
        st.caption("Answers are generated only from retrieved passages. Verify critical procedures and limits against the original manual.")
    if st.session_state.get("latest_evidence"):
        st.markdown("### Retrieved evidence")
        render_sources(st.session_state["latest_evidence"])

# ---------- Inspect corpus ----------
with inspect_tab:
    st.subheader("Indexed document passages")
    corpus = read_corpus()
    if corpus:
        df = pd.DataFrame(corpus)
        source_names = sorted(df["source"].dropna().unique().tolist())
        selected_source = st.selectbox("Filter by document", ["All documents", *source_names])
        filtered = df if selected_source == "All documents" else df[df["source"] == selected_source]
        st.caption(f"Showing {len(filtered):,} of {len(df):,} chunks")
        st.dataframe(
            filtered[["chunk_id", "source", "page", "text"]],
            use_container_width=True,
            hide_index=True,
            height=480,
        )
        jsonl = "\n".join(json.dumps(row, ensure_ascii=False) for row in corpus)
        st.download_button(
            "Export indexed chunks (JSONL)",
            jsonl.encode("utf-8"),
            file_name="techdocs_chunks.jsonl",
            mime="application/json",
        )
    else:
        st.info("No indexed passages yet. Upload PDFs and build the knowledge base first.")

# ---------- Retrieval evaluation ----------
with eval_tab:
    st.subheader("Evaluate retrieval quality")
    st.write("Upload a labelled CSV with columns `query` and `relevant_chunk_id`. Chunk IDs are available in the Knowledge Base tab.")
    qrels_upload = st.file_uploader("Evaluation labels (CSV)", type=["csv"], key="qrels_upload")
    eval_k = st.number_input("K", min_value=1, max_value=20, value=5, step=1)
    run_eval = st.button("Run Recall@K and MRR@K", disabled=(not qrels_upload or not has_index()))
    if run_eval:
        try:
            qrels = pd.read_csv(qrels_upload)
            required = {"query", "relevant_chunk_id"}
            if not required.issubset(qrels.columns):
                st.error("CSV must contain both `query` and `relevant_chunk_id` columns.")
            else:
                truth: dict[str, set[str]] = {}
                for row in qrels.itertuples(index=False):
                    truth.setdefault(str(row.query), set()).add(str(row.relevant_chunk_id))
                recalls: list[float] = []
                reciprocal_ranks: list[float] = []
                progress = st.progress(0, text="Evaluating queries...")
                for i, (query, relevant_ids) in enumerate(truth.items(), start=1):
                    results = retrieve(query, top_k=int(eval_k), use_reranker=use_reranker)
                    retrieved_ids = [str(item["chunk_id"]) for item in results]
                    recalls.append(len(set(retrieved_ids) & relevant_ids) / max(len(relevant_ids), 1))
                    first_relevant_rank = next((rank for rank, cid in enumerate(retrieved_ids, 1) if cid in relevant_ids), None)
                    reciprocal_ranks.append(1 / first_relevant_rank if first_relevant_rank else 0.0)
                    progress.progress(i / max(len(truth), 1))
                m1, m2, m3 = st.columns(3)
                m1.metric("Queries evaluated", len(truth))
                m2.metric(f"Recall@{int(eval_k)}", f"{sum(recalls) / len(recalls):.3f}" if recalls else "—")
                m3.metric(f"MRR@{int(eval_k)}", f"{sum(reciprocal_ranks) / len(reciprocal_ranks):.3f}" if reciprocal_ranks else "—")
                st.caption("Use held-out, manually verified query-to-chunk labels. These metrics measure retrieval, not answer correctness or citation faithfulness.")
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")

st.divider()
st.markdown(
    '<p class="small-muted">TechDocs AI · PDF extraction → Sentence Transformers → FAISS + BM25 → RRF → optional reranking → Groq grounded generation</p>',
    unsafe_allow_html=True,
)
