# TechDocs AI evaluation protocol

## Ground-truth CSV

Use `retrieval_citation_labels_template.csv` as the starting point. The app expects:

- `query`: a held-out engineering question.
- `relevant_chunk_ids`: semicolon-separated chunk IDs that genuinely answer the question. Obtain IDs from the Knowledge Base tab after indexing your actual PDFs.
- `expected_citations`: semicolon-separated gold source/page pairs in the format `filename.pdf|page 12`.

The template row is illustrative only. Replace it with manually verified labels from your own documents. Do not report results from the example row.

## Retrieval metrics

The app reports Recall@K and MRR@K for pretrained MiniLM and, when configured, your fine-tuned model. It compares the same labelled queries and chunk corpus. The evaluation rebuilds dense embeddings per model and combines dense and BM25 ranks with Reciprocal Rank Fusion. Cross-encoder reranking is not applied in this model comparison, so the embedding comparison is isolated from reranker effects.

## Citation metrics

Citation evaluation calls Groq for each labelled query and compares generated [filename, page N] citations against the manually supplied gold citation set. It reports citation precision, recall/coverage, and F1.

These are citation-match metrics, not a complete semantic faithfulness test. Manually inspect a representative sample to confirm that each cited passage actually supports the associated claim. Keep the evaluation questions separate from training examples.

## Recommended reporting

Report the number of held-out questions, corpus/document count, chunking settings, model versions, Recall@5, MRR@5, citation precision/recall/F1, and evaluation date. Include failed or unsupported questions rather than silently dropping them.
