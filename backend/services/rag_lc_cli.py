from backend.services.rag_pipeline import LangChainRAG

def main():
    rag = LangChainRAG(llm_model="llama3.2")  # or "llama3" depending on what you pull

    print("LangChain + Llama RAG CLI (Ctrl+C or empty line to exit)")
    while True:
        try:
            q = input("\nQ> ").strip()
            if not q:
                break
            answer = rag.answer(q)
            print("\n--- Answer ---\n")
            print(answer)
        except KeyboardInterrupt:
            break

if __name__ == "__main__":
    main()
