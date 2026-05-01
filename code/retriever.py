"""
Retriever — ChromaDB-based vector store for semantic search over the support corpus.
Uses ChromaDB's built-in ONNX MiniLM-L6-V2 embeddings (no TensorFlow needed).
"""

import shutil
from typing import List, Dict, Any, Optional

import chromadb

from config import CHROMA_PERSIST_DIR, RETRIEVAL_TOP_K
from corpus_loader import load_corpus


class CorpusRetriever:
    """
    Manages a ChromaDB vector store for the support corpus.
    Supports filtered retrieval by company.
    """

    def __init__(self, force_rebuild: bool = False):
        """
        Initialize the retriever. Builds the vector store if it doesn't exist.

        Args:
            force_rebuild: If True, rebuilds the index from scratch.
        """
        if force_rebuild and CHROMA_PERSIST_DIR.exists():
            shutil.rmtree(CHROMA_PERSIST_DIR)

        self._client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))

        # Use ChromaDB's default embedding function (ONNX MiniLM-L6-V2)
        # This avoids TensorFlow/sentence-transformers dependency issues
        self._collection = self._client.get_or_create_collection(
            name="support_corpus",
            metadata={"hnsw:space": "cosine"},
        )

        # Build index if empty
        if self._collection.count() == 0:
            print("  Building vector index (first run)...")
            self._build_index()
        else:
            print(f"  Loaded existing index with {self._collection.count()} chunks")

    def _build_index(self):
        """Load corpus and add to ChromaDB."""
        corpus = load_corpus()

        if not corpus:
            print("  [ERROR] No corpus data loaded!")
            return

        # ChromaDB has a batch limit, process in batches of 100
        batch_size = 100
        for i in range(0, len(corpus), batch_size):
            batch = corpus[i:i + batch_size]
            self._collection.add(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[c["metadata"] for c in batch],
            )
            if (i // batch_size) % 10 == 0:
                print(f"    Indexed {min(i + batch_size, len(corpus))}/{len(corpus)} chunks...")

        print(f"  Indexed {len(corpus)} chunks into ChromaDB")

    def retrieve(
        self,
        query: str,
        company: Optional[str] = None,
        top_k: int = RETRIEVAL_TOP_K,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the most relevant corpus chunks for a query.

        Args:
            query: The search query (issue text).
            company: Optional company filter (HackerRank, Claude, Visa).
            top_k: Number of results to return.

        Returns:
            List of dicts with keys: text, metadata, distance.
        """
        where_filter = None
        if company and company.strip() and company.strip().lower() != "none":
            where_filter = {"company": company.strip()}

        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=top_k,
                where=where_filter,
            )
        except Exception:
            # If filtered query fails, fall back to unfiltered
            results = self._collection.query(
                query_texts=[query],
                n_results=top_k,
            )

        # Format results
        retrieved = []
        if results and results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                retrieved.append({
                    "text": doc,
                    "metadata": meta,
                    "distance": dist,
                })

        return retrieved

    def retrieve_formatted(
        self,
        query: str,
        company: Optional[str] = None,
        top_k: int = RETRIEVAL_TOP_K,
    ) -> str:
        """
        Retrieve and format corpus chunks as a context string for the LLM.
        """
        results = self.retrieve(query, company, top_k)

        if not results:
            return "No relevant documentation found in the support corpus."

        context_parts = []
        for i, result in enumerate(results, 1):
            meta = result["metadata"]
            context_parts.append(
                f"[Source {i}] {meta.get('title', 'Unknown')} "
                f"({meta.get('company', '?')} / {meta.get('category', '?')})\n"
                f"{result['text']}"
            )

        return "\n\n---\n\n".join(context_parts)


if __name__ == "__main__":
    # Quick test
    print("Initializing retriever...")
    retriever = CorpusRetriever(force_rebuild=True)

    test_queries = [
        ("How do I add extra time for candidates?", "HackerRank"),
        ("How to delete a conversation?", "Claude"),
        ("My card was stolen", "Visa"),
        ("What is Iron Man?", None),
    ]

    for query, company in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query} (Company: {company})")
        results = retriever.retrieve(query, company, top_k=3)
        for r in results:
            print(f"  [{r['distance']:.3f}] {r['metadata']['title']}")
            print(f"    {r['text'][:100]}...")
