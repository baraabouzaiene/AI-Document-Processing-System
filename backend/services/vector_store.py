import os
import json
from typing import List, Dict, Any

import numpy as np
import faiss


# Directory where the FAISS index + metadata will be stored
INDEX_DIR = os.path.join("data", "indices")
os.makedirs(INDEX_DIR, exist_ok=True)


class VectorStore:
    """
    Small wrapper around a FAISS index + JSON metadata.
    - index_path: path to the .index file
    - meta_path : path to the .json metadata file
    """

    def __init__(self, dim: int, index_path: str, meta_path: str):
        self.dim = dim
        self.index_path = index_path
        self.meta_path = meta_path

        self.index: faiss.Index | None = None
        self.metas: List[Dict[str, Any]] = []

    # -------------------- build + save --------------------

    def build(
        self,
        embeddings: np.ndarray,
        metas: List[Dict[str, Any]],
        save_path: str | None = None,
    ) -> None:
        """
        Build a cosine-similarity FAISS index from embeddings and metas,
        then save everything to disk.
        """
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be a 2-D array")

        # Normalize for cosine similarity
        emb = embeddings.astype("float32")
        norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
        emb = emb / norms

        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(emb)
        self.metas = metas

        self.save(save_path or INDEX_DIR)

    def save(self, base_dir: str | None = None) -> None:
        """Save FAISS index + metadata JSON to disk."""
        if self.index is None:
            raise RuntimeError("No index to save. Call build() first.")

        os.makedirs(base_dir or INDEX_DIR, exist_ok=True)

        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metas, f, ensure_ascii=False, indent=2)

    # -------------------- load + search --------------------

    def load(self) -> None:
        """Load FAISS index + metadata JSON from disk."""
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"Index file not found: {self.index_path}")
        if not os.path.exists(self.meta_path):
            raise FileNotFoundError(f"Meta file not found: {self.meta_path}")

        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.metas = json.load(f)

    def search(self, query_vectors: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """
        Search top-k nearest neighbors for the given query vectors.
        Returns a flat list of metadata dicts enriched with "score".
        """
        if self.index is None:
            raise RuntimeError("Index not loaded. Call load() first.")

        if query_vectors.ndim == 1:
            query_vectors = query_vectors.reshape(1, -1)

        q = query_vectors.astype("float32")
        norms = np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
        q = q / norms

        scores, idx = self.index.search(q, k)
        results: List[Dict[str, Any]] = []

        for row, row_scores in zip(idx, scores):
            for j, score in zip(row, row_scores):
                if j < 0:
                    continue
                meta = dict(self.metas[j])
                meta["score"] = float(score)
                results.append(meta)

        return results

    # Optional: helper for LangChain retriever, if you ever need it again
    def as_langchain_retriever(self, k: int = 5):
        from langchain_community.vectorstores import FAISS as LCFAISS
        from langchain.docstore.document import Document

        if self.index is None:
            self.load()

        docs = [
            Document(
                page_content=m["content"],
                metadata={
                    "doc": m.get("doc"),
                    "page": m.get("page"),
                    "chunk_id": m.get("chunk_id"),
                },
            )
            for m in self.metas
        ]

        store = LCFAISS.from_documents(docs, embedding=None, index=self.index)
        return store.as_retriever(search_kwargs={"k": k})
