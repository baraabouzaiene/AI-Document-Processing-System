import fitz  # PyMuPDF
from loguru import logger
from backend.utils.config import DOC_DIR
import os, re

def extract_text_from_pdf(filename):
    path = os.path.join(DOC_DIR, filename)
    logger.info(f"Opening {path}")
    doc = fitz.open(path)
    text_pages = []
    for page_index in range(len(doc)):
        page = doc.load_page(page_index)
        text = page.get_text("text")
        text = re.sub(r'\s+', ' ', text).strip()
        text_pages.append({"page": page_index + 1, "text": text})
    logger.success(f"Extracted {len(text_pages)} pages.")
    return text_pages

if __name__ == "__main__":
    pages = extract_text_from_pdf( "data\documents\Bayesian model selection and misspecification testing in imaging")
    for p in pages[:2]:
        print(f"\n--- Page {p['page']} ---\n{p['text'][:500]}")



def chunk_text(text, size=600, overlap=100):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += size - overlap
    return chunks

if __name__ == "__main__":
    pages = extract_text_from_pdf("Bayesian model selection and misspecification testing in imaging.pdf")
    all_chunks = []
    for p in pages:
        chunks = chunk_text(p["text"], size=600, overlap=100)
        for idx, chunk in enumerate(chunks):
            all_chunks.append({
                "doc": "test.pdf",
                "page": p["page"],
                "chunk_id": idx,
                "content": chunk
            })
    print(f"\nTotal chunks: {len(all_chunks)}")
    for c in all_chunks[:2]:
        print(f"\n[{c['doc']} – Page {c['page']} – Chunk {c['chunk_id']}]")
        print(c['content'][:300])



