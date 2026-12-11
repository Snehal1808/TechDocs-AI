from __future__ import annotations

import json
import os
import re
from pathlib import Path

import faiss
import fitz
import numpy as np
import pandas as pd
import streamlit as st
from groq import Groq
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "fine_tuned_embedder"
STORE = ROOT / "runtime_index"
STORE.mkdir(exist_ok=True)
CHUNKS_FILE = STORE / "chunks.json"
INDEX_FILE = STORE / "vectors.faiss"
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

st.set_page_config(page_title="TechDocs AI", page_icon="📘", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.5rem;max-width:1450px}
.hero{padding:1.2rem 1.4rem;border:1px solid rgba(128,128,128,.2);border-radius:16px;margin-bottom:1rem}
.hero h1{margin:0 0 .25rem 0;font-size:2rem}.hero p{margin:0;opacity:.75}
div[data-testid="stMetric"]{border:1px solid rgba(128,128,128,.18);padding:.7rem;border-radius:12px}
</style>
""", unsafe_allow_html=True)


def get_secret(name, default=""):
    try:
        value = st.secrets.get(name)
        if value:
            return str(value).strip()
    except Exception:
        pass
    return os.getenv(name, default).strip()


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    # Use the fine-tuned model only when the complete SentenceTransformer
    # artifact is present; otherwise safely fall back to the pretrained model.
    required = ["modules.json", "model.safetensors", "config.json", "tokenizer.json"]
    if all((MODEL_DIR / name).exists() for name in required):
        return SentenceTransformer(str(MODEL_DIR), device="cpu")
    return SentenceTransformer(BASE_MODEL, device="cpu")


@st.cache_resource(show_spinner="Loading reranker...")
def load_reranker():
    return CrossEncoder(RERANKER_MODEL, device="cpu")


def clean_text(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_pdf(pdf_bytes, filename):
    pages = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for page_num, page in enumerate(pdf, 1):
            text = clean_text(page.get_text("text"))
            if text:
                pages.append({"source": filename, "page": page_num, "text": text})
    return pages


def make_chunks(pages, size, overlap):
    chunks = []
    step = max(1, size - overlap)
    for page in pages:
        text = page["text"]
        for start in range(0, len(text), step):
            part = text[start:start + size].strip()
            if len(part) >= 40:
                chunks.append({
                    "chunk_id": f'{Path(page["source"]).stem}-p{page["page"]}-c{len(chunks)+1}',
                    "source": page["source"],
                    "page": int(page["page"]),
                    "text": part,
                })
            if start + size >= len(text):
                break
    return chunks


def words(text):
    return re.findall(r"(?u)\b\w+\b", text.lower())


def build_index(chunks):
    if not chunks:
        raise ValueError("No usable PDF text was extracted.")
    vectors = load_embedder().encode(
        [c["text"] for c in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(INDEX_FILE))
    CHUNKS_FILE.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")


def read_chunks():
    if not CHUNKS_FILE.exists():
        return []
    try:
        return json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def retrieve(question, chunks, top_k, rerank=True):
    if not chunks or not INDEX_FILE.exists():
        return []
    index = faiss.read_index(str(INDEX_FILE))
    query_vector = load_embedder().encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    candidate_k = min(max(top_k * 4, top_k), len(chunks))
    _, dense_ids = index.search(query_vector, candidate_k)
    dense_rank = {int(idx): rank for rank, idx in enumerate(dense_ids[0], 1) if idx >= 0}

    bm25 = BM25Okapi([words(c["text"]) for c in chunks])
    lexical_scores = bm25.get_scores(words(question))
    lexical_ids = np.argsort(lexical_scores)[::-1][:candidate_k]
    lexical_rank = {int(idx): rank for rank, idx in enumerate(lexical_ids, 1)}

    # Reciprocal Rank Fusion combines dense semantic and BM25 lexical ranks.
    fused = []
    for idx in set(dense_rank) | set(lexical_rank):
        score = 1 / (60 + dense_rank.get(idx, 10**6))
        score += 1 / (60 + lexical_rank.get(idx, 10**6))
        fused.append((idx, score))
    fused.sort(key=lambda x: x[1], reverse=True)
    candidates = [chunks[idx].copy() for idx, _ in fused[:max(top_k * 3, top_k)]]

    if rerank and candidates:
        try:
            scores = load_reranker().predict([(question, c["text"]) for c in candidates])
            for item, score in zip(candidates, scores):
                item["rerank_score"] = float(score)
            candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
        except Exception as exc:
            st.warning(f"Cross-encoder unavailable; using hybrid ranking. Details: {exc}")
    return candidates[:top_k]


def answer_question(question, evidence, api_key, model_name):
    if not api_key:
        raise ValueError("Set GROQ_API_KEY in Streamlit Secrets or the sidebar.")
    context = "\n\n".join(
        f'[Source: {item["source"]}, page {item["page"]}]\n{item["text"]}'
        for item in evidence
    )
    response = Groq(api_key=api_key).chat.completions.create(
        model=model_name or DEFAULT_GROQ_MODEL,
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are TechDocs AI, an engineering documentation assistant. "
                    "Answer only from the supplied excerpts. Do not invent procedures, "
                    "limits, part numbers, or inspection criteria. State when evidence "
                    "is missing. Cite factual claims as [document, page N]. For safety-"
                    "critical maintenance information, tell the reader to verify against "
                    "the current approved manual."
                ),
            },
            {"role": "user", "content": f"DOCUMENT EXCERPTS:\n{context}\n\nQUESTION:\n{question}"},
        ],
    )
    return response.choices[0].message.content or "No answer was returned."


def show_evidence(items):
    for number, item in enumerate(items, 1):
        with st.expander(f'{number}. {item["source"]} · page {item["page"]}', expanded=number == 1):
            st.write(item["text"])
            st.caption(f'Chunk ID: {item["chunk_id"]}')


with st.sidebar:
    st.markdown("## 📘 TechDocs AI")
    st.caption("Engineering documentation RAG assistant")
    st.divider()
    groq_key = st.text_input(
        "Groq API key", value=get_secret("GROQ_API_KEY"), type="password",
        help="Set this securely in Streamlit Cloud → Manage app → Settings → Secrets.",
    )
    groq_model = st.text_input("Groq model", value=get_secret("GROQ_MODEL", DEFAULT_GROQ_MODEL))
    st.divider()
    chunk_size = st.slider("Chunk size (characters)", 500, 1800, 1100, 100)
    overlap = st.slider("Chunk overlap", 50, 400, 180, 10)
    top_k = st.slider("Evidence passages", 2, 10, 5)
    use_reranker = st.toggle("Cross-encoder reranking", value=True)
    st.caption("Community Cloud local storage is temporary. Re-index PDFs after a runtime restart.")

st.markdown("""
<div class="hero">
<h1>Engineering Knowledge, Made Searchable.</h1>
<p>Upload technical PDFs, retrieve evidence with hybrid search, and ask grounded questions with page-level citations.</p>
</div>
""", unsafe_allow_html=True)

chunks = read_chunks()
a, b, c = st.columns(3)
a.metric("Indexed passages", f"{len(chunks):,}")
b.metric("Indexed documents", len({x["source"] for x in chunks}))
c.metric("Embedding model", "Fine-tuned MiniLM" if (MODEL_DIR / "model.safetensors").exists() else "MiniLM baseline")

upload_tab, ask_tab, library_tab, eval_tab = st.tabs(
    ["① Upload & Index", "② Ask Documents", "③ Knowledge Base", "④ Evaluate"]
)

with upload_tab:
    st.subheader("Build your engineering knowledge base")
    st.write("Upload selectable-text PDF manuals, maintenance guides, technical reports, or notes.")
    uploads = st.file_uploader("Select PDF documents", type=["pdf"], accept_multiple_files=True)
    if uploads:
        st.caption(f"{len(uploads)} PDF(s) selected · {sum(x.size for x in uploads)/(1024*1024):.1f} MB")
    if st.button("Build / Rebuild Knowledge Base", type="primary", disabled=not uploads):
        all_chunks, reports, errors = [], [], []
        progress = st.progress(0, text="Extracting PDF text...")
        for i, upload in enumerate(uploads, 1):
            try:
                pages = extract_pdf(upload.getvalue(), Path(upload.name).name)
                doc_chunks = make_chunks(pages, chunk_size, overlap)
                all_chunks.extend(doc_chunks)
                reports.append({
                    "file": upload.name,
                    "pages_with_text": len(pages),
                    "chunks": len(doc_chunks),
                    "characters": sum(len(p["text"]) for p in pages),
                })
                if not doc_chunks:
                    errors.append(f"{upload.name}: no selectable text found; scanned PDFs need OCR.")
            except Exception as exc:
                errors.append(f"{upload.name}: {exc}")
            progress.progress(i / len(uploads), text=f"Processed {i}/{len(uploads)} PDFs")
        if all_chunks:
            try:
                with st.spinner("Embedding passages and building FAISS index..."):
                    build_index(all_chunks)
                st.session_state["ingestion_report"] = reports
                st.success(f"Indexed {len(all_chunks):,} passages from {len(reports)} PDF(s).")
                st.rerun()
            except Exception as exc:
                st.error(f"Index build failed: {exc}")
        else:
            st.error("No usable PDF text was extracted.")
        for error in errors:
            st.warning(error)
    if st.session_state.get("ingestion_report"):
        report = pd.DataFrame(st.session_state["ingestion_report"])
        st.dataframe(report, use_container_width=True, hide_index=True)
        st.download_button(
            "Download ingestion report", report.to_csv(index=False).encode("utf-8"),
            "techdocs_ingestion_report.csv", "text/csv",
        )
    st.info("Scanned/image-only PDFs, OCR, and complex table reconstruction are not supported in this prototype.")

with ask_tab:
    st.subheader("Ask your engineering documents")
    if not chunks:
        st.warning("Upload PDFs and build the knowledge base first.")
    question = st.text_area(
        "Engineering question",
        placeholder="Example: What inspection criteria are specified for the hydraulic system?",
        height=110,
    )
    if st.button("Retrieve evidence and generate answer", type="primary", disabled=(not question.strip() or not chunks)):
        try:
            with st.spinner("Searching technical passages..."):
                evidence = retrieve(question.strip(), chunks, top_k, use_reranker)
            st.session_state["last_evidence"] = evidence
            st.session_state.pop("last_answer", None)
            if evidence and groq_key:
                with st.spinner("Generating grounded answer with Groq..."):
                    st.session_state["last_answer"] = answer_question(question.strip(), evidence, groq_key, groq_model)
            elif evidence:
                st.warning("Evidence retrieved. Add a Groq API key to generate the answer.")
            else:
                st.warning("No relevant passages were retrieved.")
        except Exception as exc:
            st.error(f"Question processing failed: {exc}")
    if st.session_state.get("last_answer"):
        st.markdown("### Answer")
        st.markdown(st.session_state["last_answer"])
        st.caption("Verify safety-critical information against the current approved manual.")
    if st.session_state.get("last_evidence"):
        st.markdown("### Retrieved evidence")
        show_evidence(st.session_state["last_evidence"])

with library_tab:
    st.subheader("Knowledge base explorer")
    chunks = read_chunks()
    if chunks:
        frame = pd.DataFrame(chunks)
        options = ["All documents", *sorted(frame["source"].unique())]
        selected = st.selectbox("Filter document", options)
        view = frame if selected == "All documents" else frame[frame["source"] == selected]
        st.caption(f"Showing {len(view):,} of {len(frame):,} passages")
        st.dataframe(view, use_container_width=True, hide_index=True, height=460)
        st.download_button(
            "Export chunks as JSONL",
            "\n".join(json.dumps(x, ensure_ascii=False) for x in chunks).encode("utf-8"),
            "techdocs_chunks.jsonl", "application/json",
        )
    else:
        st.info("No indexed content yet.")

with eval_tab:
    st.subheader("Retrieval evaluation")
    st.write("Upload a labelled CSV with columns query and relevant_chunk_id.")
    labels_file = st.file_uploader("Evaluation labels", type=["csv"], key="evaluation_csv")
    k = st.number_input("K", min_value=1, max_value=20, value=5)
    if st.button("Run Recall@K and MRR@K", disabled=(labels_file is None or not chunks)):
        try:
            labels = pd.read_csv(labels_file)
            if not {"query", "relevant_chunk_id"}.issubset(labels.columns):
                st.error("CSV must contain query and relevant_chunk_id columns.")
            else:
                truth = {}
                for row in labels.itertuples(index=False):
                    truth.setdefault(str(row.query), set()).add(str(row.relevant_chunk_id))
                recalls, reciprocal_ranks = [], []
                progress = st.progress(0, text="Evaluating queries...")
                for i, (query, relevant) in enumerate(truth.items(), 1):
                    found = [x["chunk_id"] for x in retrieve(query, chunks, int(k), use_reranker)]
                    recalls.append(len(set(found) & relevant) / max(len(relevant), 1))
                    rank = next((n for n, item in enumerate(found, 1) if item in relevant), None)
                    reciprocal_ranks.append(1 / rank if rank else 0.0)
                    progress.progress(i / len(truth))
                x, y, z = st.columns(3)
                x.metric("Queries", len(truth))
                y.metric(f"Recall@{int(k)}", f"{np.mean(recalls):.3f}")
                z.metric(f"MRR@{int(k)}", f"{np.mean(reciprocal_ranks):.3f}")
                st.caption("These metrics evaluate retrieval ranking, not answer factuality or citation faithfulness.")
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")

st.divider()
st.caption("TechDocs AI · PyMuPDF → Sentence Transformers → FAISS + BM25 → RRF → Cross-encoder → Groq")
