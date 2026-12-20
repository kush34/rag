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
  <a href="#evaluation">Evaluation</a> ·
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
- **Built-in evaluation** — a 10-case suite scored on 10 metrics, including retrieval quality, groundedness, citations, and abstention.
- **Simple pipeline** — two scripts: one to ingest, one to chat, plus an optional evaluator.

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
├── chat.py                    # Retrieve context and answer questions
├── ingest.py                  # Extract, chunk, embed, and store PDF text
├── evaluate_rag.py            # 10-case / 10-metric RAG evaluation harness
├── requirements.txt           # Python dependencies
├── requirements-dev.txt       # Test dependencies
├── tests/                     # Evaluation harness tests (no Ollama required)
├── evaluation/                # Cases and generated results
│   ├── rag_eval_cases.json    # Optional, editable evaluation cases
│   └── results.json           # Generated report (git-ignored)
├── data/                      # Source PDFs (git-ignored)
└── chroma_db/                 # Generated vector database (git-ignored)
```

## Evaluation

`evaluate_rag.py` runs the same retrieval and generation pipeline as the chat
loop and scores every answer. It needs no hosted services: scores are computed
locally from the answer, the retrieved chunks, and the case metadata. An
optional local LLM judge is available via `--judge`.

### Run it

Run ingestion first, then:

```bash
python evaluate_rag.py
```

By default the script looks for `evaluation/rag_eval_cases.json`. If that file
does not exist, it **generates 10 cases from your indexed chunks**: eight or
nine questions about individual chunks, a multi-document question when a term
is shared by two PDFs, and one unanswerable question to check that the model
abstains instead of hallucinating. Save the generated cases, then edit them:

```bash
python evaluate_rag.py --write-cases
# edit evaluation/rag_eval_cases.json
python evaluate_rag.py
```

Detailed per-case results and aggregate scores are written to
`evaluation/results.json`. The command exits with `0` when every aggregate
threshold passes and `1` otherwise, so it can be used in CI.

Useful flags:

| Flag | Action |
| --- | --- |
| `--cases PATH` | Use a specific cases file |
| `--num-cases N` | Number of auto-generated cases (default `10`) |
| `--write-cases [PATH]` | Save the cases so they can be edited |
| `--limit N` | Run only the first N cases |
| `--judge MODEL` | Score relevance, faithfulness, and citations with a local Ollama model |
| `--max-latency-ms MS` | Per-case latency budget (default `15000`) |
| `--output PATH` | Where to write the JSON report |
| `--collection NAME` | Chroma collection to evaluate |

### The 10 metrics

Each case is scored from `0` to `1` on every metric that applies. Metrics that
do not apply (for example retrieval on an unanswerable question) are omitted
from the aggregate rather than counted as failures.

| # | Metric | What it checks |
| --- | --- | --- |
| 1 | `retrieval_hit` | An expected source/page appears in the top-k chunks |
| 2 | `mrr` | Reciprocal rank of the first relevant chunk |
| 3 | `context_precision` | Share of retrieved chunks from expected sources |
| 4 | `source_coverage` | Share of expected sources that were retrieved |
| 5 | `keyword_recall` | Share of expected answer terms present in the answer |
| 6 | `answer_relevance` | Question terms appear in the answer (or judge score) |
| 7 | `faithfulness` | Answer terms are supported by retrieved context (or judge score) |
| 8 | `citation_correctness` | The answer names an expected source (or judge score) |
| 9 | `abstention_correctness` | Refuses when unanswerable and answers when answerable |
| 10 | `latency` | The answer was produced within the latency budget |

### Case format

```json
{
  "config": {
    "max_latency_ms": 15000,
    "thresholds": { "retrieval_hit": 0.8, "faithfulness": 0.7 }
  },
  "cases": [
    {
      "id": "refunds",
      "question": "How long do customers have to request a refund?",
      "answerable": true,
      "expect_abstain": false,
      "expected_sources": [{ "source": "policy.pdf", "page": 2 }],
      "expected_keywords": ["30 days", "thirty days"],
      "reference_answer": "Customers can request a refund within 30 days."
    },
    {
      "id": "off-topic",
      "question": "What is the warranty on the ZX-9000 blender?",
      "answerable": false,
      "expect_abstain": true,
      "expected_sources": [],
      "expected_keywords": []
    }
  ]
}
```

A case file can also be a plain JSON list of cases. `expected_sources` entries
may omit `page` to match any page of a document. Reference answers are never
sent to the generation model; they are documentation for the case author.

### Thresholds and limitations

Default gates are `retrieval_hit` ≥ 0.8, `mrr` ≥ 0.5, `context_precision` ≥ 0.3,
`source_coverage` ≥ 0.8, `keyword_recall` ≥ 0.5, `answer_relevance` ≥ 0.4,
`faithfulness` ≥ 0.7, `citation_correctness` ≥ 0.5,
`abstention_correctness` ≥ 0.9, and `latency` ≥ 0.8. Override any of them under
`config.thresholds` in the cases file.

The built-in checks are lexical proxies: they catch missing sources, made-up
terms, wrong citations, and unexpected refusals, but they cannot judge subtle
semantic correctness. Use `--judge llama3.2` for a model-based score of
relevance, faithfulness, and citations; the judge divides its 1–5 scores by 5
and replaces metrics 6–8. Judge output is non-deterministic and adds one LLM
call per case, so it is not enabled by default and the deterministic metrics
still run if the judge fails.

### Tests

The harness tests use a fake collection and stub the LLM, so they run without
Ollama or an index:

```bash
pip install -r requirements-dev.txt
pytest -q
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
| Evaluation cases | `evaluate_rag.py` | `evaluation/rag_eval_cases.json` if present, else 10 generated cases |
| Latency budget | `evaluate_rag.py` | `15000` ms |

To rebuild the index from scratch, remove the generated database and run ingestion again:

```bash
rm -rf chroma_db
python ingest.py
```

## Troubleshooting

- **`No PDF files found.`** — Make sure your files are in `data/` and end in `.pdf`.
- **Ollama connection errors** — Confirm Ollama is running and the required models have been pulled.
- **Collection not found** — Run `python ingest.py` before starting the chat.
- **Unexpected answers** — Use `debug` in the chat loop to inspect the retrieved chunks, then run `python evaluate_rag.py` to see which quality metrics regressed.
- **`No cases file found`** — This is normal; cases are generated from the indexed chunks. Add `--write-cases` to save and edit them.
- **Evaluation exits with `1`** — One or more aggregate thresholds failed. Check the summary table and `evaluation/results.json`.

---

<p align="center">
  Built with <a href="https://ollama.com/">Ollama</a>, <a href="https://www.trychroma.com/">ChromaDB</a>, and <a href="https://pymupdf.readthedocs.io/">PyMuPDF</a>.
</p>
