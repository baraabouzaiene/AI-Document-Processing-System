import os, json, faiss, numpy as np
from dotenv import load_dotenv
load_dotenv()
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from backend.services.embeddings_service import embed_texts


from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from backend.services.embeddings_service import embed_texts

INDEX_DIR = os.getenv("INDEX_DIR", "./data/indices")
os.makedirs(INDEX_DIR, exist_ok=True)

class VectorStore:
    def __init__(self, dim, index_path, meta_path):
        self.index_path = index_path
        self.meta_path  = meta_path
        self.index = faiss.IndexFlatIP(dim)  # use cosine with normalized vectors
        self.meta = []  # list[dict]

    def add(self, vectors: np.ndarray, metas: list[dict]):
        assert len(vectors) == len(metas)
        self.index.add(vectors)
        self.meta.extend(metas)
    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)

    def load(self):
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

    def search(self, qvec: np.ndarray, k=5):
        D, I = self.index.search(qvec.astype(np.float32), k)
        results = []
        for idx in I[0]:
            if idx == -1: continue
            results.append(self.meta[idx])
        return results

    def as_langchain_retriever(self, k=5):
      return FAISS(
        index=self.index,
        docstore=None,
        index_to_docstore_id=None,
        embedding_function=MiniLM_Embeddings()
    ).as_retriever(search_kwargs={"k": k})




# adding Langchain FAISS retriever instead of my custom code


class MiniLM_Embeddings(Embeddings):
    def embed_documents(self, texts):
        from backend.services.embeddings_service import embed_texts
        return embed_texts(texts).tolist()

    def embed_query(self, text):
        from backend.services.embeddings_service import embed_texts
        return embed_texts([text])[0].tolist()
