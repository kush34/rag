import chromadb
import ollama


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

client = chromadb.PersistentClient(path=CHROMA_DIR)

collection = client.get_collection(name=COLLECTION_NAME)


# ============================================================
# Create embedding for user query
# ============================================================


def create_embedding(text: str):

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=text,
    )

    return response["embeddings"][0]


# ============================================================
# Retrieve relevant chunks
# ============================================================


def retrieve_context(query: str):

    query_embedding = create_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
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


def generate_answer(question: str, context):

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
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    return response["message"]["content"]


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

    print(f"Documents in database: {collection.count()}")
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
        # Retrieval
        # ----------------------------------------------------

        print("\nSearching documents...")

        try:
            context = retrieve_context(question)

        except Exception as error:
            print("\nError while searching documents:")
            print(error)
            print()

            continue

        # ----------------------------------------------------
        # Show retrieved chunks
        # ----------------------------------------------------

        if debug:
            print_retrieved_chunks(context)

        # ----------------------------------------------------
        # Generate answer
        # ----------------------------------------------------

        print("\nGenerating answer...\n")

        try:
            answer = generate_answer(
                question,
                context,
            )

        except Exception as error:
            print("Error while generating answer:")
            print(error)
            print()

            continue

        # ----------------------------------------------------
        # Answer
        # ----------------------------------------------------

        print("Assistant:")
        print(answer)

        # ----------------------------------------------------
        # Sources
        # ----------------------------------------------------

        print("\nSources:")

        seen_sources = set()

        for item in context:
            source_key = (
                item["source"],
                item["page"],
            )

            if source_key in seen_sources:
                continue

            seen_sources.add(source_key)

            print(f"- {item['source']} (page {item['page']})")

        print()


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()
