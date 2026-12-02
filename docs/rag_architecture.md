# Local RAG Architecture Handbook

## Purpose

This knowledge base gives teams a private way to ask questions over internal
documents. Documents never leave the local machine: parsing, chunking,
embedding, vector search, and optional language-model generation all run
against local services.

## Ingestion pipeline

The ingestion command recursively scans the `docs` directory for PDF, Markdown,
and plain-text files. For every file it computes a SHA-256 digest over the raw
bytes. The digest is stored in each ChromaDB chunk's metadata. On the next run,
a file whose digest and chunk count match the stored values is skipped without
being embedded again.

When a file changes, the pipeline embeds the new chunks first, then deletes the
old chunks for that source path and writes the replacements. This ordering
keeps the previous index available if the embedding model fails. Files removed
from the docs directory are deleted from ChromaDB during the same
synchronization pass.

## Chunking strategy

The ingestion pipeline uses sentence-boundary chunking with a target size of
512 tokens and an overlap of 64 tokens. Splitting happens page by page for PDFs,
so every chunk keeps an accurate `page_number`. Each chunk also stores
`file_name`, `chunk_id`, `chunk_index`, `source_path`, `doc_hash`,
`token_count`, and the number of chunks in its source document.

## Retrieval

The retriever combines dense semantic search with BM25 keyword search. Dense
candidates come from the BAAI/bge-small-en-v1.5 sentence-transformer model,
which produces 384-dimensional normalized embeddings. Keyword candidates come
from an in-memory BM25Okapi index built over the same chunks.

The two ranked lists are fused with reciprocal rank fusion (RRF). Before
fusion, every candidate must pass the evidence gate: a minimum cosine
similarity of 0.65. A keyword match cannot bypass that gate. If no chunk passes,
the answer is exactly "Insufficient evidence in indexed documents".

## Citation contract

Answers are generated from numbered source blocks. The model must return
structured JSON mapping each sentence to one or more source identifiers. The
application formats citations itself as `[file_name, p. X]`, so a model cannot
invent a file name or page number. Every factual sentence ends with at least
one citation. Responses that fail validation are replaced by verbatim,
cited extractive excerpts or by the insufficient-evidence message.

## Operational notes

The default vector store is a persistent ChromaDB collection in `chroma_db`.
The default embedding device is CPU, and can be changed to `cuda` with the
`EMBEDDING_DEVICE` environment variable. The optional generation backend is
Ollama by default, with any OpenAI-compatible chat-completions endpoint
supported as an alternative.
