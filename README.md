# TechDocs AI — Retrieval-Augmented Technical Assistant

A Streamlit-based RAG prototype for question answering over technical PDF documentation. The system combines dense semantic retrieval, BM25 lexical retrieval, Reciprocal Rank Fusion (RRF), cross-encoder reranking, and Groq answer generation with page-level source citations.

## Architecture

1. **Ingestion:** PyMuPDF extracts text page by page from selectable-text PDFs.
2. **Chunking:** page-aware overlapping text chunks retain source filename and page number.
3. **Embeddings:** Sentence Transformers encodes chunks and questions. The app supports a complete local fine-tuned model or a Hugging Face Hub model ID, with pretrained all-MiniLM-L6-v2 as the baseline.
4. **Retrieval:** FAISS inner-product search (normalized embeddings) is combined with BM25 using RRF.
5. **Reranking:** a CrossEncoder reranks the fused candidate passages.
6. **Generation:** Groq generates a grounded response with source/page citations.
7. **Evaluation:** manually labelled retrieval and citation evaluation, including baseline-versus-fine-tuned Recall@K and MRR@K.
8. **Persistence:** optional Supabase Storage saves the active FAISS index, chunk metadata, and embedding-model metadata so Community Cloud can restore them after a runtime restart.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Set environment variables or Streamlit secrets:

```toml
GROQ_API_KEY = "your-groq-api-key"
GROQ_MODEL = "llama-3.3-70b-versatile"
```

## Fine-tuned model

The repository's current model directory must contain the full Sentence Transformers artifact including model weights. If the model weights are not committed locally, upload the complete trained model directory to Hugging Face and set:

```toml
HF_MODEL_ID = "your-account/your-techdocs-embedder"
# Only for a private Hub repository:
HF_TOKEN = "hf_your_read_token"
```

Select **fine-tuned** in the sidebar and rebuild the knowledge base. The app records which embedding model was used to build the active index and warns if the sidebar selection changes. Document and query vectors must always use the same embedding model.

## Persistent storage on Streamlit Community Cloud

Community Cloud local storage is ephemeral. To retain the derived index and chunks, create a **private** Supabase Storage bucket and configure:

```toml
SUPABASE_URL = "https://YOUR_PROJECT.supabase.co"
SUPABASE_KEY = "YOUR_SERVER_SIDE_STORAGE_KEY"
SUPABASE_BUCKET = "techdocs-ai"
```

After configuring these secrets, rebuild the knowledge base. The app uploads the FAISS index, chunk JSON, and model metadata, then attempts to restore them on a later cold start. The original PDFs are not stored by this feature. Use private storage for confidential manuals and never commit API keys.

## Evaluation

See [evaluation/README.md](evaluation/README.md) and [the CSV template](evaluation/retrieval_citation_labels_template.csv).

The labelled dataset should contain:
- `query`: held-out question.
- `relevant_chunk_ids`: semicolon-separated gold chunk IDs.
- `expected_citations`: semicolon-separated gold filename/page values such as `manual.pdf|page 12`.

The app reports Recall@K and MRR for pretrained and fine-tuned embedding models. It can also generate answers with Groq and compare extracted filename/page citations against manually annotated gold citations, reporting citation precision, recall/coverage, and F1. These citation-match scores do not replace human review of semantic support.

Do not report metrics until the labels have been manually verified against the source documents. The starter training triplets are illustrative training examples, not a held-out benchmark.

## Current limitations

- Scanned/image-only PDFs require OCR, which is not included.
- Complex tables and diagrams may not be extracted reliably.
- Supabase persistence is optional and stores derived text chunks and indexes, not uploaded source PDFs.
- Citation metrics are based on exact source/page matching and require manual audit.
- This repository intentionally uses Streamlit directly; FastAPI is not included.
