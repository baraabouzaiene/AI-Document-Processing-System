import os, numpy as np
from dotenv import load_dotenv
from backend.services.embeddings_service import embed_texts
from backend.services.vector_store import VectorStore, INDEX_DIR

load_dotenv()
INDEX_PATH = os.path.join(INDEX_DIR, "flat.index")
META_PATH  = os.path.join(INDEX_DIR, "meta.json")

def load_vs(dim_hint=384):
    vs = VectorStore(dim_hint, INDEX_PATH, META_PATH)
    vs.load()
    return vs

if __name__ == "__main__":
    vs = load_vs()
    while True:
        q = input("\nAsk: ").strip()
        if not q: break
        qvec = embed_texts([q])
        if qvec.ndim == 1: qvec = qvec.reshape(1, -1)
        qvec = qvec / (np.linalg.norm(qvec, axis=1, keepdims=True) + 1e-12)
        results = vs.search(qvec, k=5)
        for r in results:
            print(f"- (Doc: {r['doc']}, Page: {r['page']}, Chunk: {r['chunk_id']})")
            print("  ", r["content"][:180].replace("\n"," ") + "...")
