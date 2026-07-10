"""
Retriever stage: Owns the ChromaDB collection. Used by both phases:
  - Ingestion (Phase 1) calls add_chunks() to embed + write chunks.
  - Query time (Phase 2) calls semantic_search() to embed a query and
    fetch the top_k most relevant chunks for it.

Keeping both read and write behind one class means there is a single
place that owns the Chroma client/collection, instead of ingestion.py
and query code each opening their own connection.
"""

import chromadb
from config import get_embedding


class Retreiver:
    def __init__(self, collection_name: str = "documents"):
        """Initialize retriever with a ChromaDB collection."""
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: list[str],
        ids: list[str] | None = None,
        metadatas: list[dict] | None = None,
    ) -> None:
        """Add document chunks to the vector store."""
        if not ids:
            ids = [f"chunk_{i}" for i in range(self.collection.count(), self.collection.count() + len(chunks))]

        embeddings = []
        for i, chunk in enumerate(chunks):
            print(f"  embedding chunk {i + 1}/{len(chunks)}...", flush=True)
            embeddings.append(get_embedding(text=chunk))

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )

    def semantic_search(self, query: str, top_k: int = 3) -> list[str]:
        """Return top_k most relevant chunks for the given query."""
        query_embedding = get_embedding(text=query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        return results["documents"][0]
