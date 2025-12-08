import os
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Any

from dotenv import load_dotenv

# Your own services
from backend.services.embeddings_service import embed_texts
from backend.services.vector_store import VectorStore, INDEX_DIR

# LangChain + Ollama (for generative answers)
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate

load_dotenv()

# Paths for your FAISS index
INDEX_PATH = os.path.join(INDEX_DIR, "flat.index")
META_PATH = os.path.join(INDEX_DIR, "meta.json")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class RAGConfig:
    top_k: int = 5
    max_chars_context: int = 2500
    mode: str = "extractive"  # "extractive" | "generative"


# Prompt for the LLM
GEN_PROMPT = """You are an assistant helping a student understand a **single scientific PDF**.

You will be given:
- A user question
- A CONTEXT made of several relevant excerpts from the PDF

Rules:
- Use ONLY the information from the CONTEXT.
- If the answer is not clearly in the context, say:
  "I don't know based on the document."
- Be clear and concise (3–6 sentences).
- Explain in simple English, avoid heavy formulas unless needed.

--------------------
CONTEXT:
{context}

--------------------
QUESTION:
{question}

Now answer:
"""


# ---------------------------------------------------------------------------
# RAG pipeline (both extractive & generative)
# ---------------------------------------------------------------------------

class RAGPipeline:
    """
    RAG pipeline on top of your custom VectorStore.

    - EXTRACTIVE: returns the most relevant chunks with citations
    - GENERATIVE: uses a local Llama model (via Ollama + LangChain) to
      synthesize an answer from the retrieved chunks.
    """

    def __init__(self, dim_hint: int = 384, config: RAGConfig | None = None):
        self.config = config or RAGConfig()

        # Load your FAISS index + metadata
        self.vs = VectorStore(dim_hint, INDEX_PATH, META_PATH)
        self.vs.load()

        # If we will generate answers, prepare the LLM + prompt
        if self.config.mode == "generative":
            self.llm = ChatOllama(
                model="llama3.2",  # must match the model you pulled with `ollama pull llama3.2`
                temperature=0.2,
            )
            self.prompt = PromptTemplate(
                template=GEN_PROMPT,
                input_variables=["context", "question"],
            )
        else:
            self.llm = None
            self.prompt = None

    # -------- Retrieval & context building --------------------------------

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

    # -------- Answer modes -------------------------------------------------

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

    def _answer_generative(self, question: str, chunks: List[Dict[str, Any]], context: str) -> str:
        """
        Generative answer using the local Llama model via LangChain + Ollama.
        """
        if not chunks:
            return (
                "I couldn't find any clearly relevant passage for this question "
                "in the indexed document, so I prefer not to invent an answer."
            )

        prompt_str = self.prompt.format(context=context, question=question)
        resp = self.llm.invoke(prompt_str)
        return getattr(resp, "content", str(resp))

    # -------- Public API ---------------------------------------------------

    def answer(self, question: str) -> Dict[str, Any]:
        """
        Main entrypoint:
          - answer: string
          - chunks: list of dicts
          - citations: list of {doc, page, chunk_id}
          - mode: "extractive" or "generative"
        """
        chunks = self._retrieve(question)
        context = self._build_context(chunks)

        if self.config.mode == "generative":
            answer = self._answer_generative(question, chunks, context)
        else:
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
# Small manual test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Change mode here to "extractive" or "generative"
    cfg = RAGConfig(mode="generative", top_k=5, max_chars_context=2500)
    rag = RAGPipeline(config=cfg)

    q = "Explain in simple terms what Bayesian model selection is in this paper."
    result = rag.answer(q)
    print("MODE:", result["mode"])
    print("ANSWER:\n", result["answer"])
