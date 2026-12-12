# 📘 TechDocs AI
### Retrieval-Augmented Technical Assistant for Engineering Documents

TechDocs AI is a Streamlit-based document intelligence prototype that lets users upload technical PDF documents, ask questions in natural language, and inspect the passages used to generate an answer.

Rather than asking an LLM to answer from general knowledge alone, the application retrieves relevant text from the user's uploaded documents and supplies that evidence to the language model. Answers include document and page references so users can return to the original source.

**Live demo:** https://techdocs-ai.streamlit.app/  
**Repository:** https://github.com/Snehal1808/TechDocs-AI

> **Safety note:** This is a document-assistance prototype, not a certified engineering or aircraft-maintenance decision system. Always verify safety-critical procedures, limits, and instructions against the current approved source documentation.

---

## ✨ Features

- **PDF ingestion:** Extracts selectable text from one or more PDF manuals, guides, reports, and notes using PyMuPDF.
- **Page-aware chunking:** Splits extracted text into overlapping passages while retaining the source filename, page number, and chunk ID.
- **Semantic retrieval:** Encodes passages and questions with Sentence Transformers and searches their vectors using FAISS.
- **Hybrid retrieval:** Combines semantic search with BM25 keyword search using Reciprocal Rank Fusion (RRF).
- **Optional reranking:** Uses a CrossEncoder to rerank candidate passages for a given question.
- **Grounded answer generation:** Uses a Groq-hosted Llama model to generate responses from retrieved excerpts.
- **Source references:** Prompts the answer model to cite factual claims in [filename, page N] format and to state when the supplied evidence is insufficient.
- **Knowledge base explorer:** Browse indexed passages by document and export them as JSONL.
- **Retrieval evaluation:** Compare pretrained and fine-tuned embedding models using Recall@K and MRR with manually labelled queries.
- **Citation evaluation:** Compare generated filename/page references against manually labelled expected citations.
- **Optional cloud persistence:** Store the FAISS index, chunk metadata, and embedding-model metadata in a private Supabase Storage bucket for restoration after Streamlit runtime restarts.

## 🧠 How it works

### Indexing a document

1. A user uploads a selectable-text PDF.
2. PyMuPDF extracts text page by page.
3. The text is split into overlapping chunks, retaining source and page metadata.
4. Sentence Transformers converts each chunk into a normalized vector.
5. FAISS stores the vectors for similarity search.
6. The chunks remain available for BM25 lexical retrieval and source display.
7. If Supabase is configured, the app uploads the index and metadata to cloud storage.

### Answering a question

1. The user enters a question.
2. The selected embedding model converts the question into a vector.
3. FAISS retrieves semantically similar passages.
4. BM25 retrieves keyword-relevant passages.
5. RRF combines the two ranked result lists.
6. The optional CrossEncoder reranks the candidate passages.
7. The selected evidence is sent to Groq with instructions to answer only from the supplied excerpts.
8. The response and retrieved passages are displayed, including source filenames and page numbers.

### Architecture overview

~~~text
                 DOCUMENT INDEXING
                 -----------------
Technical PDFs
     |
     v
PyMuPDF text extraction (page-aware)
     |
     v
Overlapping text chunks + source metadata
     |
     v
Sentence Transformers embeddings
     |
     v
FAISS vector index  --------------------+
     |                                  |
     +---- Chunk metadata / BM25 -------+
                                        |
                                  Supabase Storage
                                  (optional persistence)


                  QUESTION ANSWERING
                  ------------------
User question
     |
     +----> Sentence Transformer ----> FAISS dense retrieval
     |
     +-------------------------------> BM25 lexical retrieval
                                         |
                                         v
                              Reciprocal Rank Fusion
                                         |
                                         v
                              CrossEncoder reranking
                                  (optional)
                                         |
                                         v
                              Retrieved evidence passages
                                         |
                                         v
                                Groq-hosted Llama
                                         |
                                         v
                         Answer + document/page citations
~~~

## 🧰 Technology stack

| Component | Technology | Purpose |
|---|---|---|
| User interface | Streamlit | Web application and interactive workflow |
| PDF parsing | PyMuPDF | Extract selectable PDF text page by page |
| Data handling | Python, pandas, NumPy | Text processing, metadata, and evaluation |
| Embedding model | Sentence Transformers | Encode passages and questions |
| Fine-tuned model hosting | Hugging Face Hub | Host and load the custom embedding model |
| Vector search | FAISS | Similarity search over normalized vectors |
| Keyword search | rank-bm25 | Lexical retrieval |
| Rank fusion | Reciprocal Rank Fusion | Combine dense and lexical rankings |
| Reranking | CrossEncoder (cross-encoder/ms-marco-MiniLM-L-6-v2) | Re-score candidate question-passage pairs |
| Answer generation | Groq API + Llama | Generate evidence-grounded responses |
| Persistent storage | Supabase Storage | Store the active index and metadata across runtime restarts |

## 🚀 Run locally

### 1. Clone the repository

~~~bash
git clone https://github.com/Snehal1808/TechDocs-AI.git
cd TechDocs-AI
~~~

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

~~~powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
~~~

**macOS / Linux:**

~~~bash
python -m venv .venv
source .venv/bin/activate
~~~

### 3. Install dependencies

~~~bash
pip install -r requirements.txt
~~~

### 4. Configure secrets

For local development, create .streamlit/secrets.toml (do not commit this file):

~~~toml
GROQ_API_KEY = "your_groq_api_key"
GROQ_MODEL = "llama-3.3-70b-versatile"

# Hugging Face model repository containing the Sentence Transformer artifact
HF_MODEL_ID = "your-huggingface-username/your-model-repository"

# Only required if the Hugging Face model repository is private
HF_TOKEN = "your_huggingface_read_token"

# Optional: Supabase persistence
SUPABASE_URL = "https://YOUR_PROJECT_REF.supabase.co"
SUPABASE_KEY = "your_server_side_supabase_secret"
SUPABASE_BUCKET = "techdocs-ai"
~~~

Alternatively, provide the values as environment variables. Never commit API keys, tokens, or service credentials.

### 5. Start the application

~~~bash
streamlit run streamlit_app.py
~~~

Open the local URL printed by Streamlit (usually http://localhost:8501).

## 🤗 Configure the fine-tuned embedding model

The sidebar provides three embedding choices:

- **auto:** Prefer the complete local model artifact, then the configured Hugging Face model, otherwise use the pretrained baseline.
- **fine-tuned:** Load the local fine-tuned artifact or the model specified by HF_MODEL_ID.
- **baseline:** Use sentence-transformers/all-MiniLM-L6-v2.

For Hugging Face loading, upload the **contents** of the Sentence Transformer model directory to the root of the model repository. The root should contain files such as:

~~~text
config.json
config_sentence_transformers.json
model.safetensors
modules.json
sentence_bert_config.json
tokenizer.json
tokenizer_config.json
1_Pooling/
2_Normalize/
~~~

Do not upload only a parent directory that leaves these files nested one level down. The repository root must be directly loadable by SentenceTransformer(HF_MODEL_ID).

After setting HF_MODEL_ID, select **fine-tuned** in the app and rebuild the knowledge base. The model used to build the index must also be used to embed questions at retrieval time. If you change the embedding model, rebuild the index.

## ☁️ Configure Supabase persistence

Streamlit Community Cloud's local filesystem is not durable across runtime restarts. Optional Supabase Storage persistence saves these derived artifacts:

~~~text
<bucket>/
└── active/
    ├── vectors.faiss
    ├── chunks.json
    └── embedding_model.json
~~~

1. Create a Supabase project.
2. Create a **private** Storage bucket (the default bucket name in this project is techdocs-ai).
3. Configure SUPABASE_URL, SUPABASE_KEY, and SUPABASE_BUCKET in Streamlit secrets.
4. Rebuild the knowledge base in the app.
5. Confirm the three objects appear under the bucket's active/ path.
6. Restart the Streamlit app and confirm that the indexed passages are restored.

The app stores the FAISS index, extracted text chunks, and model metadata. This feature does **not** upload or preserve the original PDF files. Keep confidential documentation in appropriately protected storage. A server-side Supabase secret key is privileged: never expose it in client-side code or source control.

## 📊 Evaluation

The **Evaluate** tab accepts a manually annotated CSV with these required columns:

| Column | Description |
|---|---|
| query | Evaluation question |
| relevant_chunk_ids | Relevant chunk IDs separated by semicolons |
| expected_citations | Expected source/page citations separated by semicolons, e.g. manual.pdf|page 12 |

A template is provided at [evaluation/retrieval_citation_labels_template.csv](evaluation/retrieval_citation_labels_template.csv). See [evaluation/README.md](evaluation/README.md) for the evaluation workflow.

The app can report:

- **Recall@K:** the fraction of labelled relevant chunks retrieved in the top K.
- **MRR@K:** the reciprocal rank of the first relevant retrieved chunk, averaged over queries.
- **Citation precision, recall/coverage, and F1:** filename/page matches between generated citations and manually labelled expected citations.

The retrieval comparison evaluates pretrained versus fine-tuned embeddings with dense + BM25 retrieval and RRF. It is intended to isolate the embedding-model effect; it does not include the CrossEncoder reranker in that comparison. Citation string matching checks source/page references, not whether the cited passage semantically supports every claim. Review examples manually before reporting results.

**Model-training caveat:** A successful fine-tuning run does not by itself demonstrate an improvement. Use a representative, held-out set of real engineering questions and manually verified relevance labels before claiming that the fine-tuned model outperforms the baseline.

## 📁 Repository layout

~~~text
TechDocs-AI/
├── streamlit_app.py
├── requirements.txt
├── README.md
├── DEPLOYMENT_PERSISTENCE_AND_MODEL.md
├── evaluation/
│   ├── README.md
│   └── retrieval_citation_labels_template.csv
└── .github/
    └── workflows/
        └── python-syntax.yml
~~~

The runtime_index/ directory is generated at runtime and should not be committed. The fine-tuned model directory can be supplied locally or loaded from Hugging Face.

## ⚠️ Current limitations

- Scanned/image-only PDFs are not OCR-processed.
- Complex tables, diagrams, and layout-heavy pages may not be reconstructed reliably from extracted text.
- Retrieval quality depends on document quality, chunk settings, embedding quality, and evaluation coverage.
- Generated answers can still be incomplete or incorrect; citations must be checked against the original document.
- Supabase persistence is optional and does not store the original uploaded PDFs.
- The fine-tuned model should not be described as better than the baseline until a valid held-out evaluation demonstrates that result.
- This project is a prototype and must not be used as the sole basis for safety-critical engineering or maintenance decisions.

## 🔭 Possible future improvements

- Add OCR and improved table extraction for scanned and layout-heavy documents.
- Add document-level access control and user-specific knowledge bases.
- Expand the manually labelled evaluation dataset with real engineering questions.
- Evaluate answer faithfulness and citation support with human review.
- Add richer document previews and citation navigation.

## 📄 License

Add a license file before redistributing this project. Until then, no license is specified by this repository.
