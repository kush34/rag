<h1 align="center">📄 PDF RAG Chat</h1>

<p align="center">
  <strong>A small, fully local RAG app for asking questions about your PDFs.</strong>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://ollama.com/"><img src="https://img.shields.io/badge/Ollama-Local%20LLMs-000000" alt="Ollama"></a>
  <a href="https://www.trychroma.com/"><img src="https://img.shields.io/badge/ChromaDB-Vector%20store-FF6B6B" alt="ChromaDB"></a>
  <a href="#how-it-works"><img src="https://img.shields.io/badge/Data-Stays%20local-2E8B57" alt="Data stays local"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#project-layout">Project layout</a>
</p>

---

**PDF RAG Chat** extracts text from PDFs in `data/`, embeds it with Ollama, stores the vectors in a local ChromaDB database, and uses a local LLM to answer questions from the retrieved context. Everything runs on your machine — no API keys and no data leaves your computer.

## Features

- **Fully local** — Ollama handles embeddings and generation; ChromaDB stores vectors on disk.
- **Source-aware answers** — every chunk keeps its PDF filename and page number.
- **Grounded responses** — the model is instructed to answer only from the retrieved context.
- **Debug mode** — toggle retrieval details to see exactly which chunks were used.
- **Simple pipeline** — two scripts: one to ingest, one to chat.

## Quick start

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally
- The models used by the scripts:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

### 1. Install dependencies

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

### 2. Add your PDFs

Put the PDF files you want to query in the `data/` directory.

### 3. Build the index

```bash
python ingest.py
```

This chunks each PDF page, creates embeddings with `nomic-embed-text`, and writes the vectors to `chroma_db/`.

### 4. Start chatting

```bash
python chat.py
```

Ask a question at the `You:` prompt. Type `debug` to toggle the retrieved chunks and their distances.

## Usage

```text
You: What are the main conclusions of the report?
Assistant: ...
```

Commands available inside the chat loop:

| Command | Action |
| --- | --- |
| `debug` | Toggle display of retrieved chunks and distances |
| `exit` / `quit` | Leave the program |

> [!TIP]
> Run `python ingest.py` before `python chat.py`. The chat script expects the `pdf_documents` collection to already exist in `chroma_db/`.

## How it works

1. **Extract** — PyMuPDF reads each PDF in `data/` and pulls text page by page.
2. **Chunk** — pages are split into overlapping chunks (1,000 characters with 200 characters of overlap).
3. **Embed** — each chunk is embedded locally with Ollama's `nomic-embed-text`.
4. **Store** — chunks, embeddings, and source metadata are saved in ChromaDB.
5. **Retrieve** — your question is embedded and matched against the top 5 chunks.
6. **Answer** — `llama3.2` generates a response using only the retrieved context.

## Project layout

```text
.
├── chat.py            # Retrieve context and answer questions
├── ingest.py          # Extract, chunk, embed, and store PDF text
├── requirements.txt   # Python dependencies
├── data/              # Source PDFs (git-ignored)
└── chroma_db/         # Generated vector database (git-ignored)
```

## Configuration

The main settings live at the top of each script:

| Setting | File | Default |
| --- | --- | --- |
| Embedding model | `ingest.py`, `chat.py` | `nomic-embed-text` |
| LLM model | `chat.py` | `llama3.2` |
| Collection name | `ingest.py`, `chat.py` | `pdf_documents` |
| Chunk size / overlap | `ingest.py` | `1000` / `200` |
| Top K retrieved chunks | `chat.py` | `5` |

To rebuild the index from scratch, remove the generated database and run ingestion again:

```bash
rm -rf chroma_db
python ingest.py
```

## Troubleshooting

- **`Your sign-in is not valid for this app. Run eniloop login again.`** — This message
  comes from the Eniloo CLI/auth layer, not from this app. The scripts here only talk to a
  local Ollama instance and ChromaDB; they never sign in, hold credentials, or read
  tokens. Re-authenticate the tooling with `eniloo login`, then re-run the command. If it
  keeps happening, capture the exact command, environment, and stack trace for Eniloo
  support instead of patching this app.
- **`No PDF files found.`** — Make sure your files are in `data/` and end in `.pdf`.
- **Ollama connection errors** — Confirm Ollama is running and the required models have been pulled.
- **Collection not found** — Run `python ingest.py` before starting the chat.
- **Unexpected answers** — Use `debug` in the chat loop to inspect the retrieved chunks.

---

<p align="center">
  Built with <a href="https://ollama.com/">Ollama</a>, <a href="https://www.trychroma.com/">ChromaDB</a>, and <a href="https://pymupdf.readthedocs.io/">PyMuPDF</a>.
</p>
