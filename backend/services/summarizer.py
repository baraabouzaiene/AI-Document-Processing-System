import os
import logging
from typing import Optional

from langchain_ollama import ChatOllama
from backend.services.document_parser import extract_text_from_pdf

logger = logging.getLogger(__name__)

# Default document (old paper), used only as a fallback
DEFAULT_PDF = "Bayesian model selection and misspecification testing in imaging.pdf"

# LLM client (Ollama)
llm = ChatOllama(model="llama3.2", temperature=0.2)

SUMMARY_PROMPT = """You are an AI assistant helping a student understand a technical PDF.

Write a clear, structured summary of the following text.

Your answer must be organized in three sections with headings:

Summary
- 3–5 bullet points with the global idea of the document.

Main Ideas/Contributions
- Bullet list of the most important technical ideas, methods, or contributions.

Explanation
- Explain the core idea in simple terms, as if you were explaining to a motivated bachelor student.

Text to summarize:
------------------
{text}
"""


def _pick_pdf_name(pdf_name: Optional[str] = None) -> str:
    """
    Decide which PDF to summarize:
    1) if pdf_name is given, use it
    2) else if data/documents/uploaded.pdf exists, use that
    3) otherwise fall back to DEFAULT_PDF
    """
    if pdf_name is not None:
        return pdf_name

    # data/documents/uploaded.pdf
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    docs_dir = os.path.join(base_dir, "data", "documents")
    uploaded_path = os.path.join(docs_dir, "uploaded.pdf")

    if os.path.exists(uploaded_path):
        return "uploaded.pdf"

    return DEFAULT_PDF


def summarize_document(
    raw_text: Optional[str] = None,
    pdf_name: Optional[str] = None,
) -> str:
    """
    Summarize either:
      - a raw text (raw_text not None), OR
      - a PDF document (raw_text is None, pdf_name or uploaded/default is used)

    This signature is backward compatible with previous code that called:
      summarize_document()
      summarize_document(some_text)
    """
    # 1) Get text to summarize
    if raw_text is not None:
        text = raw_text
    else:
        chosen_pdf = _pick_pdf_name(pdf_name)
        logger.info(f"Summarizing PDF: {chosen_pdf}")
        pages = extract_text_from_pdf(chosen_pdf)
        text = "\n\n".join(p["text"] for p in pages)

    # Optional: truncate very long text for the LLM
    max_chars = 12000
    if len(text) > max_chars:
        text = text[:max_chars]

    prompt = SUMMARY_PROMPT.format(text=text)

    # 2) Call the local LLM via Ollama
    response = llm.invoke(prompt)
    return getattr(response, "content", str(response))
