
# 📄 **DocuMind – AI Document Intelligence System**

*Local PDF Understanding • Semantic Search • Extractive QA • LLM Summarization • Streamlit UI*

---

## 🚀 Overview

**DocuMind** is a fully local intelligent system capable of:

* Extracting text from PDF documents
* Chunking and preprocessing content
* Generating semantic embeddings
* Building a FAISS similarity index
* Retrieving relevant passages (RAG extractive)
* Answering questions based on document content
* Producing global or targeted summaries using a **local LLM (Ollama)**
* Providing a clean and interactive **Streamlit interface**

This project works **100% offline**, making it ideal for research, confidential documents, and academic use.

---

## 🧠 **Architecture**

```mermaid
flowchart TD
    A[PDF Upload] --> B[Text Extraction (PyMuPDF)]
    B --> C[Chunking]
    C --> D[Sentence-Transformers Embeddings]
    D --> E[FAISS Index]
    E --> F[RAG Pipeline - Extractive QA]
    E --> G[LLM Summarization (Ollama)]
    F --> H[Streamlit UI]
    G --> H
```

---

## 🔧 **Technologies & Libraries**

### **Document Processing**

* `PyMuPDF (fitz)` – fast text extraction
* Custom chunking logic

### **Embeddings & NLP**

* `Sentence-Transformers`
* Model: **all-MiniLM-L6-v2**
* Embedding dimension: **384**

### **Semantic Search**

* **FAISS** – cosine similarity search
* Local vector index
* top_k nearest neighbors retrieval

### **Generative Model (Summaries)**

* **Ollama + Llama 3.2**
* Works offline
* Used for both global and chunk-level summaries

### **Backend**

* `vector_store.py` – FAISS index builder
* `rag_pipeline.py` – RAG extractive retrieval
* `summarizer.py` – LLM-based summarization
* `document_parser.py` – PDF extraction

### **Frontend**

* **Streamlit** – simple interactive UI
* PDF upload
* Automatic reindexing
* QA module
* Summarization module

---

## 📦 Project Structure

```
AI-Document-Processing-System/
│
├── backend/
│   ├── services/
│   │   ├── embeddings_service.py
│   │   ├── vector_store.py
│   │   ├── rag_pipeline.py
│   │   ├── summarizer.py
│   │   ├── document_parser.py
│
├── data/
│   ├── documents/
│   ├── index/
│
├── ui/
│   ├── app.py   ← Streamlit interface
│
└── README.md
```

---

## ▶️ **How to Run**

### **1. Create environment**

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
.venv\Scripts\activate      # Windows
```

### **2. Install dependencies**

```bash
pip install -r requirements.txt
```

### **3. Launch Ollama**

```bash
ollama pull llama3.2
```

### **4. Run Streamlit app**

```bash
streamlit run ui/app.py
```

---

## 🖥️ **Features Demo**

### ✔️ Ask any question about a PDF

Retrieves most relevant chunks + citations.

### ✔️ Summarize the entire document

LLM generates a clean global summary.

### ✔️ Summarize only retrieved passages

Great for targeted questions.

### ✔️ Auto-indexing

Every uploaded PDF triggers embedding + FAISS rebuild.

---

## 📚 Example Questions

* *What is the main contribution of this paper?*
* *Explain the methodology used.*
* *What are the numerical results?*
* *What problem does the paper address?*

---

## 📌 Future Improvements

* OCR integration (Tesseract)
* Multi-document semantic search
* Vision models for PDF images
* Q-RAG generative answering

---
