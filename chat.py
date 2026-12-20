import time

try:
    import chromadb
except ImportError:  # Keep this module importable without the optional deps.
    chromadb = None

try:
    import ollama
except ImportError:  # Keep this module importable without the optional deps.
    ollama = None


# ============================================================
# Configuration
# ============================================================

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "pdf_documents"

EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:latest"

TOP_K = 5


# ============================================================
# ChromaDB
# ============================================================

_collection = None


def get_collection():
    """Return the Chroma collection, creating the client lazily.

    Importing this module should not require a populated database. This is
    important for the evaluation runner and for unit tests.
    """

    global _collection

    if _collection is not None:
        return _collection

    if chromadb is None:
        raise RuntimeError(
            "chromadb is not installed. Run: pip install -r requirements.txt"
        )

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    _collection = client.get_collection(name=COLLECTION_NAME)

    return _collection


# ============================================================
# Create embedding for user query
# ============================================================


def create_embedding(text: str):

    if ollama is None:
        raise RuntimeError(
            "ollama is not installed. Run: pip install -r requirements.txt"
        )

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=text,
    )

    return response["embeddings"][0]


# ============================================================
# Retrieve relevant chunks
# ============================================================


def retrieve_context(
    query: str,
    collection=None,
    top_k: int = TOP_K,
):
    """Retrieve the top-k chunks for ``query``.

    ``collection`` can be supplied by callers (including the evaluation
    runner) to avoid touching the module-level Chroma client.
    """

    if collection is None:
        collection = get_collection()

    query_embedding = create_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    context = []

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances,
    ):
        context.append(
            {
                "text": document,
                "source": metadata.get("source", "Unknown"),
                "page": metadata.get("page", "Unknown"),
                "distance": distance,
            }
        )

    return context


# ============================================================
# Build context for LLM
# ============================================================


def build_context(context):

    context_text = ""

    for i, item in enumerate(context, start=1):
        context_text += (
            f"\n"
            f"========== Context {i} ==========\n"
            f"Source: {item['source']}\n"
            f"Page: {item['page']}\n"
            f"{item['text']}\n"
        )

    return context_text


# ============================================================
# Generate answer
# ============================================================


def generate_answer(
    question: str,
    context,
    model: str = LLM_MODEL,
):

    if ollama is None:
        raise RuntimeError(
            "ollama is not installed. Run: pip install -r requirements.txt"
        )

    context_text = build_context(context)

    prompt = f"""
You are a helpful assistant answering questions using the
provided PDF documents.

IMPORTANT RULES:

1. Answer using ONLY the provided context.
2. Do not invent or assume information.
3. If the context does not contain enough information to answer
   the question, say:
   "I couldn't find the answer in the provided documents."
4. Give a concise but useful explanation.
5. When possible, mention the relevant source and page.

Question:
{question}

Retrieved context:
{context_text}
"""

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    return response["message"]["content"]


# ============================================================
# End-to-end answer helper (used by the CLI and the evaluator)
# ============================================================


def answer_question(
    question: str,
    collection=None,
    top_k: int = TOP_K,
    model: str = LLM_MODEL,
):
    """Retrieve context and generate an answer for ``question``.

    Returns a dictionary with the answer, retrieved chunks, unique sources,
    and timings. Keeping this as a programmatic API lets the evaluation
    harness reuse exactly the same pipeline as the chat CLI.
    """

    started = time.perf_counter()

    context = retrieve_context(
        question,
        collection=collection,
        top_k=top_k,
    )

    retrieved_at = time.perf_counter()

    answer = generate_answer(
        question,
        context,
        model=model,
    )

    finished = time.perf_counter()

    seen_sources = set()
    sources = []

    for item in context:
        source_key = (
            item["source"],
            item["page"],
        )

        if source_key in seen_sources:
            continue

        seen_sources.add(source_key)
        sources.append(
            {
                "source": item["source"],
                "page": item["page"],
                "distance": item["distance"],
            }
        )

    return {
        "question": question,
        "answer": answer,
        "context": context,
        "sources": sources,
        "model": model,
        "top_k": top_k,
        "retrieval_ms": (retrieved_at - started) * 1000,
        "generation_ms": (finished - retrieved_at) * 1000,
        "total_ms": (finished - started) * 1000,
    }


# ============================================================
# Debug retrieved chunks
# ============================================================


def print_retrieved_chunks(context):

    print("\n")
    print("=" * 70)
    print("RETRIEVED CHUNKS")
    print("=" * 70)

    for i, item in enumerate(context, start=1):
        print(f"\n--- Chunk {i} ---")
        print(f"Source:   {item['source']}")
        print(f"Page:     {item['page']}")
        print(f"Distance: {item['distance']}")
        print()
        print(item["text"])

    print("\n" + "=" * 70)


# ============================================================
# Chat loop
# ============================================================


def main():

    print("=" * 70)
    print("PDF RAG Chat")
    print("=" * 70)

    try:
        collection = get_collection()
        document_count = collection.count()
    except Exception as error:
        print("\nCould not open the document collection:")
        print(error)
        print("\nRun 'python ingest.py' first, or check your configuration.")
        return

    print(f"Documents in database: {document_count}")
    print(f"Embedding model:       {EMBEDDING_MODEL}")
    print(f"LLM model:             {LLM_MODEL}")
    print(f"Top K:                 {TOP_K}")

    print("\nType 'exit' to quit.")
    print("Type 'debug' to toggle retrieved-chunk debugging.\n")

    debug = False

    while True:
        try:
            question = input("You: ").strip()

        except KeyboardInterrupt:
            print("\nGoodbye.")
            break

        except EOFError:
            print("\nGoodbye.")
            break

        if not question:
            continue

        # ----------------------------------------------------
        # Exit
        # ----------------------------------------------------

        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        # ----------------------------------------------------
        # Toggle debug mode
        # ----------------------------------------------------

        if question.lower() == "debug":
            debug = not debug

            status = "ON" if debug else "OFF"

            print(f"Debug mode: {status}\n")

            continue

        # ----------------------------------------------------
        # Retrieval + generation
        # ----------------------------------------------------

        print("\nSearching documents...")

        try:
            result = answer_question(
                question,
                collection=collection,
            )

        except Exception as error:
            print("\nError while answering the question:")
            print(error)
            print()

            continue

        # ----------------------------------------------------
        # Show retrieved chunks
        # ----------------------------------------------------

        if debug:
            print_retrieved_chunks(result["context"])
            print(f"\nRetrieval: {result['retrieval_ms']:.0f} ms")
            print(f"Generation: {result['generation_ms']:.0f} ms")

        # ----------------------------------------------------
        # Answer
        # ----------------------------------------------------

        print("\nAssistant:")
        print(result["answer"])

        # ----------------------------------------------------
        # Sources
        # ----------------------------------------------------

        print("\nSources:")

        for source in result["sources"]:
            print(f"- {source['source']} (page {source['page']})")

        print()


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()
