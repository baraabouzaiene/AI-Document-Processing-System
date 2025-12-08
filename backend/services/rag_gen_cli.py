from backend.services.rag_pipeline import RAGPipeline, RAGConfig

def main():
    cfg = RAGConfig(mode="generative", top_k=5, max_chars_context=2500)
    rag = RAGPipeline(config=cfg)

    print("Generative RAG CLI (Ctrl+C or empty line to exit)\n")
    while True:
        try:
            q = input("Q> ").strip()
            if not q:
                break

            result = rag.answer(q)
            print("\n--- Answer ---\n")
            print(result["answer"])
            print("\n--- Mode:", result["mode"], "---\n")
        except KeyboardInterrupt:
            break

if __name__ == "__main__":
    main()
