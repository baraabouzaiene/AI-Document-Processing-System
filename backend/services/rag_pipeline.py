import os
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Any

from dotenv import load_dotenv

# Custom RAG imports (your own services)
from backend.services.embeddings_service import embed_texts
from backend.services.vector_store import VectorStore, INDEX_DIR

# LangChain + Ollama imports (for the generative RAG)
from langchain_ollama import ChatOllama
from langchain_community.vectorstores import FAISS as LCFAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

load_dotenv()

# Paths for YOUR custom FAISS index (already used by your extractive RAG)
INDEX_PATH = os.path.join(INDEX_DIR, "flat.index")
META_PATH = os.path.join(INDEX_DIR, "meta.json")


# ---------------------------------------------------------------------------
# 1) Custom EXTRACTIVE RAG pipeline (already working)
# ---------------------------------------------------------------------------

@dataclass
class RAGConfig:
    top_k: int = 5
    max_chars_context: int = 2500
    mode: str = "extractive"  # later you could add "generative"


class RAGPipeline:
    """
    Custom extractive RAG pipeline using your own VectorStore and sentence-transformer
    embeddings. This is the one you already tested with `ask_cli`.
    """

    def __init__(self, dim_hint: int = 384, config: RAGConfig | None = None):
        self.config = config or RAGConfig()

        # Load your own FAISS index + metadata
        self.vs = VectorStore(dim_hint, INDEX_PATH, META_PATH)
        self.vs.load()

    def _retrieve(self, question: str) -> List[Dict[str, Any]]:
        """Embed the question and retrieve top-k relevant chunks from your VectorStore."""
        qvec = embed_texts([question])
        if qvec.ndim == 1:
            qvec = qvec.reshape(1, -1)

        # normalize for cosine similarity
        qvec = qvec / (np.linalg.norm(qvec, axis=1, keepdims=True) + 1e-12)

        results = self.vs.search(qvec, k=self.config.top_k)
        return results

    def _build_context(self, chunks: List[Dict[str, Any]]) -> str:
        """
        Concatenate the top chunks into a context string, truncated to max_chars_context.
        """
        parts = []
        total_len = 0

        for ch in chunks:
            snippet = ch["content"].replace("\n", " ")
            header = f"[Doc: {ch['doc']} – Page {ch['page']} – Chunk {ch['chunk_id']}] "
            segment = header + snippet
            if total_len + len(segment) > self.config.max_chars_context:
                break
            parts.append(segment)
            total_len += len(segment)

        return "\n\n".join(parts)

    def _answer_extractive(self, question: str, chunks: List[Dict[str, Any]], context: str) -> str:
        """
        Simple extractive answer: show the most relevant passages with citations.
        """
        if not chunks:
            return (
                "Je n'ai pas trouvé de passage clairement pertinent pour cette question "
                "dans le document indexé. Il est possible que l'information ne soit pas présente."
            )

        answer_lines = [
            f"Question : {question}",
            "",
            "Voici les passages les plus pertinents trouvés dans le document :",
            "",
        ]

        for ch in chunks:
            snippet = ch["content"].replace("\n", " ")
            snippet = snippet[:280] + "..." if len(snippet) > 280 else snippet
            cite = f"(Doc: {ch['doc']}, Page: {ch['page']}, Chunk: {ch['chunk_id']})"
            answer_lines.append(f"- {snippet} {cite}")

        answer_lines.append("")
        answer_lines.append(
            "Note : cette réponse est extractive (basée sur des extraits du texte)."
        )

        return "\n".join(answer_lines)

    def answer(self, question: str) -> Dict[str, Any]:
        """
        Main entrypoint for your custom RAG:
          - answer: string
          - chunks: list of dicts
          - citations: list of {doc, page, chunk_id}
          - mode: "extractive"
        """
        chunks = self._retrieve(question)
        context = self._build_context(chunks)

        answer = self._answer_extractive(question, chunks, context)

        citations = [
            {"doc": ch["doc"], "page": ch["page"], "chunk_id": ch["chunk_id"]}
            for ch in chunks
        ]

        return {
            "question": question,
            "answer": answer,
            "mode": self.config.mode,
            "citations": citations,
            "chunks": chunks,
        }


# ---------------------------------------------------------------------------
# 2) LangChain + Llama RAG (generative, using LangChain FAISS index)
# ---------------------------------------------------------------------------

PROMPT = """You are an AI assistant helping a student understand a technical PDF.

Use ONLY the information from the context below to answer the question.
If the answer is not in the context, say that you don't know and suggest the user check the original document.

Context:
{context}

Question:
{question}

Answer in clear, concise English, and reference the document in your explanation when helpful.
"""


class LangChainRAG:
    """
    RAG implementation using LangChain + Ollama (Llama).

    IMPORTANT:
    - It assumes a LangChain FAISS index has been created and saved under:
        ./data/faiss_langchain/
      with HuggingFaceEmbeddings("sentence-transformers/all-MiniLM-L6-v2").
    - This index must be built with LangChain's `FAISS.from_texts(...)`, not
      your custom VectorStore.
    """

    def __init__(self, llm_model: str = "llama3.2"):
        # Load the same embedding model that was used to build the LangChain FAISS index
        self.embedding = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # Load LangChain-style FAISS index
        self.vs = LCFAISS.load_local(
            "./data/faiss_langchain/",
            embeddings=self.embedding,
            allow_dangerous_deserialization=True,
        )

        # Retriever used by RetrievalQA
        self.retriever = self.vs.as_retriever(search_kwargs={"k": 5})

        # Local LLM via Ollama
        self.llm = ChatOllama(
            model=llm_model,
            temperature=0.2,
        )

        prompt = PromptTemplate(
            template=PROMPT,
            input_variables=["context", "question"],
        )

        # Build the RAG chain
        self.chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=self.retriever,
            chain_type="stuff",
            chain_type_kwargs={"prompt": prompt},
        )

    def answer(self, question: str) -> str:
        """
        Ask a question to the LangChain RAG pipeline.
        Returns a plain string answer (result["result"]).
        """
        result = self.chain.invoke({"query": question})
        if isinstance(result, dict) and "result" in result:
            return result["result"]
        return str(result)


# ---------------------------------------------------------------------------
# Small manual test for your custom RAG
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rag = RAGPipeline()
    q = "What is Bayesian model selection?"
    result = rag.answer(q)
    print(result["answer"])
