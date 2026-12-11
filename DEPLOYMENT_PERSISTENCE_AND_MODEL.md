# Fine-tuned model and persistent storage setup

## Fine-tuned Sentence Transformer

The repository's local `fine_tuned_embedder/` folder must contain the complete Sentence Transformers artifact, including model weights. A folder containing only config/tokenizer files is not a complete model.

For Community Cloud, the app supports a Hugging Face Hub model repository:

1. Upload the complete trained `fine_tuned_embedder` folder to a Hugging Face model repository.
2. In Streamlit Community Cloud → Manage app → Settings → Secrets, set:

```toml
HF_MODEL_ID = "your-huggingface-username/your-techdocs-embedder"
# Only if the Hugging Face repository is private:
HF_TOKEN = "hf_your_read_token"
```

3. In the sidebar choose **fine-tuned** (or **auto** to prefer it when available).
4. Rebuild the PDF knowledge base after changing embedding models. The document vectors and query vectors must use the same model.

If the model repository is public, HF_TOKEN is not required. Never commit tokens to GitHub.

## Persistent index storage on Streamlit Community Cloud

Community Cloud's local filesystem is ephemeral. The app can persist the FAISS index and chunk metadata in a private Supabase Storage bucket.

1. Create a Supabase project.
2. Create a **private** Storage bucket named `techdocs-ai` (or choose another name).
3. In Streamlit Cloud Secrets set:

```toml
SUPABASE_URL = "https://YOUR_PROJECT.supabase.co"
SUPABASE_KEY = "YOUR_SERVICE_ROLE_OR_STORAGE_KEY"
SUPABASE_BUCKET = "techdocs-ai"
```

4. Rebuild the knowledge base. The app uploads `active/vectors.faiss` and `active/chunks.json`; on a later cold start it attempts to restore them.

Use a restricted server-side key, never expose it in the UI or commit it. Treat uploaded engineering documents as potentially confidential: use a private bucket and only documents you are authorized to store. The app persists the derived index and text chunks, not original PDF files.

If these secrets are absent, the app continues to work with runtime-local storage, but the index may disappear after a restart.
