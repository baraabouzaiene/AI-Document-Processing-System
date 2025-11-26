import os, numpy as np
from backend.services.document_parser import extract_text_from_pdf, chunk_text
from backend.services.embeddings_service import embed_texts
from backend.services.vector_store import VectorStore, INDEX_DIR

DOC_NAME = "Bayesian model selection and misspecification testing in imaging.pdf"  

def collect_chunks(doc_name):
    pages = extract_text_from_pdf(doc_name)
    metas, texts = [], []
    for p in pages:
        chs = chunk_text(p["text"], size=600, overlap=100)
        for i, c in enumerate(chs):
            metas.append({"doc": doc_name, "page": p["page"], "chunk_id": i, "content": c})
            texts.append(c)
    return metas, texts

if __name__ == "__main__":
    metas, texts = collect_chunks(DOC_NAME)
    vecs = embed_texts(texts)
    if vecs.ndim == 1: vecs = vecs.reshape(1, -1)

    # normalize for cosine (safe for OpenAI or ST)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    vecs = vecs / norms

    dim = vecs.shape[1]
    vs = VectorStore(dim, os.path.join(INDEX_DIR, "flat.index"), os.path.join(INDEX_DIR, "meta.json"))
    vs.add(vecs, metas)
    vs.save()
    print(f"Indexed {len(metas)} chunks in {INDEX_DIR}")
