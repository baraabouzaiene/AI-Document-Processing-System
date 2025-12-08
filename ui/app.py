import os
import sys
import traceback

import streamlit as st

# -------------------------------------------------------------------
# Fix Python path so we can import backend.*
# -------------------------------------------------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.services.rag_pipeline import RAGPipeline
from backend.services.summarizer import summarize_document
from backend.services.document_parser import extract_text_from_pdf
from backend.services.embeddings_service import embed_texts
from backend.services.vector_store import VectorStore, INDEX_DIR

# Paths to FAISS index / metadata (same as in build_index.py)
INDEX_PATH = os.path.join(INDEX_DIR, "flat.index")
META_PATH = os.path.join(INDEX_DIR, "meta.json")

# -------------------------------------------------------------------
# Streamlit config
# -------------------------------------------------------------------
st.set_page_config(
    page_title="DocuMind – Intelligent PDF Question Answering",
    page_icon="📄",
    layout="wide",
)

st.title("📄 DocuMind – Intelligent PDF Question Answering")
st.write(
    "Posez des questions, affichez les passages pertinents, "
    "ou générez un résumé du document."
)

# -------------------------------------------------------------------
# Cached loader for the RAG pipeline (always uses current FAISS index)
# -------------------------------------------------------------------
@st.cache_resource
def load_rag():
    try:
        rag = RAGPipeline()
        return rag, None
    except Exception as e:
        return None, e


# -------------------------------------------------------------------
# Sidebar: document upload + (re)index
# -------------------------------------------------------------------
st.sidebar.header("📌 Document")

uploaded = st.sidebar.file_uploader("📤 Importer un document PDF", type=["pdf"])

if uploaded is not None:
    # Where we store PDFs
    docs_dir = os.path.join(PROJECT_ROOT, "data", "documents")
    os.makedirs(docs_dir, exist_ok=True)

    pdf_name = "uploaded.pdf"
    pdf_path = os.path.join(docs_dir, pdf_name)

    # Save uploaded file
    with open(pdf_path, "wb") as f:
        f.write(uploaded.read())

    st.sidebar.info("PDF importé. Reconstruction de l'index FAISS…")

    # 1) Extraire le texte du nouveau PDF
    pages = extract_text_from_pdf(pdf_name)  # la fonction ajoute le bon chemin

    # 2) Découper en chunks
    chunks = []
    chunk_size = 600
    overlap = 100

    for p in pages:
        words = p["text"].split()
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            text_chunk = " ".join(words[start:end])

            chunks.append(
                {
                    "doc": pdf_name,
                    "page": p["page"],
                    "chunk_id": len(chunks),
                    "content": text_chunk,
                }
            )
            start += chunk_size - overlap

    # 3) Embeddings
    texts = [c["content"] for c in chunks]
    embeddings = embed_texts(texts)

    # 4) Construire et sauvegarder l'index FAISS
    vs = VectorStore(embeddings.shape[1], INDEX_PATH, META_PATH)
    vs.build( embeddings, chunks, INDEX_DIR)

    # 5) Forcer le rechargement de la pipeline RAG avec le nouvel index
    load_rag.clear()

    st.sidebar.success("Index FAISS régénéré ✔️ (document : uploaded.pdf)")


# -------------------------------------------------------------------
# Charger la pipeline RAG
# -------------------------------------------------------------------
rag, err = load_rag()
if err:
    st.error("❌ Erreur lors du chargement de la pipeline RAG.")
    st.code("".join(traceback.format_exception_only(type(err), err)))
    st.stop()

# -------------------------------------------------------------------
# Question Answering
# -------------------------------------------------------------------
st.subheader("❓ Posez une question")

question = st.text_area(
    "Votre question :",
    placeholder="Ex : What is Bayesian model selection?",
    height=90,
)

col1, col2 = st.columns(2)
with col1:
    top_k = st.slider("Nombre de passages", 1, 10, 5)
with col2:
    max_chars = st.slider("Contexte maximum (caractères)", 500, 5000, 2500, step=500)

if st.button("🔍 Lancer la recherche", type="primary"):
    if not question.strip():
        st.warning("Veuillez entrer une question.")
    else:
        rag.config.top_k = top_k
        rag.config.max_chars_context = max_chars

        with st.spinner("Recherche des passages pertinents…"):
            try:
                result = rag.answer(question)
            except Exception as e:
                st.error("❌ Erreur pendant la génération de la réponse.")
                st.code("".join(traceback.format_exception_only(type(e), e)))
            else:
                st.success("✅ Réponse générée.")
                st.markdown("### 🧠 Réponse extractive")
                st.code(result["answer"])

                st.markdown("### 📚 Passages récupérés")
                for i, ch in enumerate(result["chunks"]):
                    with st.expander(
                        f"Passage {i+1} – Doc: {ch['doc']} | Page: {ch['page']} | Chunk: {ch['chunk_id']}",
                        expanded=(i == 0),
                    ):
                        st.write(ch["content"])

                st.markdown("### 🔎 Métadonnées")
                st.json(
                    {
                        "mode": result.get("mode", "extractive"),
                        "num_chunks": len(result.get("chunks", [])),
                        "citations": result.get("citations", []),
                    }
                )

# -------------------------------------------------------------------
# Global document summary (uses your summarizer service)
# -------------------------------------------------------------------
st.markdown("---")
st.subheader("📄 Résumé global du document")

st.write(
    "Cliquez sur le bouton ci-dessous pour générer un résumé global du document "
    "(basé sur le texte complet extrait du PDF)."
)

if st.button("Générer un résumé global"):
    with st.spinner("Génération du résumé…"):
        try:
            summary = summarize_document()
        except Exception as e:
            st.error("❌ Erreur pendant la génération du résumé.")
            st.code("".join(traceback.format_exception_only(type(e), e)))
        else:
            st.success("✅ Résumé généré.")
            st.write(summary)
