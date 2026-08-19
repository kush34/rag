from pathlib import Path

import chromadb
import ollama
import fitz


# -------------------------
# Configuration
# -------------------------

PDF_DIR = Path("data")
CHROMA_DIR = "chroma_db"

EMBEDDING_MODEL = "nomic-embed-text:latest"
COLLECTION_NAME = "pdf_documents"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# -------------------------
# PDF extraction
# -------------------------


def extract_pdf_text(pdf_path: Path):
    documents = []

    pdf = fitz.open(pdf_path)

    for page_number, page in enumerate(pdf):
        text = page.get_text("text").strip()

        if not text:
            continue

        documents.append(
            {
                "text": text,
                "source": pdf_path.name,
                "page": page_number + 1,
            }
        )

    pdf.close()

    return documents


# -------------------------
# Text chunking
# -------------------------


def chunk_text(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# -------------------------
# Generate embedding
# -------------------------


def create_embedding(text: str):
    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=text,
    )

    return response["embeddings"][0]


# -------------------------
# Main ingestion
# -------------------------


def main():

    # Create Chroma client
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    pdf_files = list(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found.")
        return

    print(f"Found {len(pdf_files)} PDF(s).")

    document_id = 0

    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")

        pages = extract_pdf_text(pdf_path)

        for page in pages:
            chunks = chunk_text(page["text"])

            print(f"Page {page['page']}: {len(chunks)} chunks")

            for chunk in chunks:
                embedding = create_embedding(chunk)

                collection.add(
                    ids=[f"chunk_{document_id}"],
                    embeddings=[embedding],
                    documents=[chunk],
                    metadatas=[
                        {
                            "source": page["source"],
                            "page": page["page"],
                        }
                    ],
                )

                document_id += 1

    print("\nIngestion complete.")
    print(f"Stored {document_id} chunks.")

    print(f"Collection contains {collection.count()} documents.")


if __name__ == "__main__":
    main()
