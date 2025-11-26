import json
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from backend.services.document_parser import extract_text_from_pdf, chunk_text

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

DOC = "Bayesian model selection and misspecification testing in imaging.pdf"

pages = extract_text_from_pdf(DOC)

texts = []
metadatas = []

for p in pages:
    chunks = chunk_text(p["text"], size=600, overlap=100)
    for idx, ch in enumerate(chunks):
        texts.append(ch)
        metadatas.append({
            "doc": DOC,
            "page": p["page"],
            "chunk_id": idx
        })

# Build FAISS index
db = FAISS.from_texts(texts, embedding=embedding, metadatas=metadatas)

db.save_local("./data/faiss_langchain/")
print("LangChain FAISS index saved.")
