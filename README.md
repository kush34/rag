# PDF RAG Chat

A small local RAG demo that:

1. Extracts text from PDFs in `data/`
2. Chunks and embeds the text with Ollama
3. Stores embeddings in a local ChromaDB database
4. Lets you ask questions against the indexed documents

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally
- The Ollama models used by the scripts:
  - `nomic-embed-text`
  - `llama3.2`

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Pull the Ollama models if you have not already:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

4. Put your PDF files in the `data/` directory.

## Ingest Documents

Run the ingestion script to extract text and build the ChromaDB index:

```bash
python ingest.py
```

This creates or updates the local `chroma_db/` directory. That directory is ignored by Git because it is generated data.

## Chat With the PDFs

After ingestion, start the chat app:

```bash
python chat.py
```

Useful commands inside the chat loop:

- `debug` toggles retrieved chunk output
- `exit` or `quit` leaves the program

## Project Layout

- `ingest.py` ingests PDFs into ChromaDB
- `chat.py` answers questions from the indexed documents
- `data/` holds source PDFs and is ignored by Git
- `chroma_db/` holds the generated vector database and is ignored by Git
