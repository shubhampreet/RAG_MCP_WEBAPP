# RAG_MCP_WEBAPP
This is a RAG application which implements hybrid search (dense embeddings and BM25, combined with reciprocal rank fusion) followed by cross-encoder reranking. Exposed the pipeline as MCP tools, serving both AI clients and a FastAPI web app from one backend. Added image-aware PDF ingestion, using Claude to describe pages containing images.
