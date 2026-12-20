# Introduction to Retrieval-Augmented Generation

Retrieval-Augmented Generation is a technique that combines a retrieval system with a generative language model. Instead of answering only from knowledge stored in its parameters, the model first retrieves relevant passages from an external document collection. Those passages are placed into the prompt as context, and the model generates an answer grounded in that context. RAG reduces hallucinations because the model can point to source material instead of inventing facts. RAG also keeps answers up to date, since updating the document collection is far cheaper than retraining the model.

Chunking is the process of splitting long documents into smaller overlapping passages before indexing them. Chunk size involves a trade-off. Small chunks give precise retrieval but may lose surrounding context. Large chunks preserve context but dilute relevance and consume more of the prompt. Overlap between neighbouring chunks prevents important sentences from being cut in half at a boundary. Good chunking often matters more than the choice of model.

<!-- page -->
# Embeddings and Vector Search

An embedding is a dense numeric vector that represents the meaning of a piece of text. Texts with similar meaning have embeddings that point in similar directions. Cosine similarity measures the angle between two vectors and is the standard way to compare embeddings. A vector database stores embeddings and finds the nearest neighbours of a query vector quickly, even across millions of chunks. Popular vector databases include FAISS, Chroma, Pinecone and pgvector.

TF-IDF is a classic sparse retrieval method based on term frequency and inverse document frequency. TF-IDF rewards words that appear often in one chunk but rarely across the whole collection. Sparse retrieval is excellent for exact keywords, names and technical terms. Dense retrieval with embeddings is better for paraphrases and semantic similarity. Hybrid search combines sparse and dense retrieval and usually beats either method alone.

<!-- page -->
# Evaluating a RAG System

Evaluation of a RAG system has two halves: retrieval quality and generation quality. Retrieval quality asks whether the right chunks were found, using measures such as recall at k and mean reciprocal rank. Generation quality asks whether the answer is faithful to the retrieved context, which is called faithfulness or groundedness. An answer can be fluent and still be wrong if it ignores the retrieved passages. Citations make evaluation easier because a human can check each claim against its source page.

A common failure mode is the lost in the middle problem, where models pay less attention to context placed in the middle of a long prompt. Re-ranking retrieved chunks with a cross-encoder model improves precision before generation. Query rewriting expands a vague user question into a clearer search query. Together, hybrid search, re-ranking and query rewriting form the standard recipe for production RAG systems.
