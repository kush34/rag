#!/usr/bin/env python3
"""Evaluate the PDF RAG pipeline on a set of answerable and unanswerable cases.

The script reuses the exact retrieval and generation code from ``chat.py`` and
scores every answer with ten checks:

 1. retrieval_hit          expected source/page appears in the retrieved chunks
 2. mrr                    rank of the first relevant chunk (reciprocal rank)
 3. context_precision      share of retrieved chunks that come from expected sources
 4. source_coverage        share of expected sources that were retrieved
 5. keyword_recall         expected answer terms found in the answer
 6. answer_relevance       answer stays on topic for the question
 7. faithfulness           answer claims are supported by the retrieved context
 8. citation_correctness   the answer cites an expected source
 9. abstention_correctness unanswerable questions are refused, answerable ones answered
10. latency                end-to-end time stays under a configurable limit

The deterministic checks need no extra services beyond the ones the app already
uses. ``--judge`` additionally asks a local Ollama model to score relevance,
faithfulness, and citations.

If no cases file exists, ten cases are generated from the indexed chunks so the
suite works with any PDF collection. Use ``--write-cases`` to save them and edit
them by hand.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import chat


DEFAULT_CASES_PATH = Path("evaluation/rag_eval_cases.json")
DEFAULT_RESULTS_PATH = Path("evaluation/results.json")
DEFAULT_NUM_CASES = 10
DEFAULT_MAX_LATENCY_MS = 15000

DEFAULT_THRESHOLDS = {
    "retrieval_hit": 0.8,
    "mrr": 0.5,
    "context_precision": 0.3,
    "source_coverage": 0.8,
    "keyword_recall": 0.5,
    "answer_relevance": 0.4,
    "faithfulness": 0.7,
    "citation_correctness": 0.5,
    "abstention_correctness": 0.9,
    "latency": 0.8,
}

METRIC_DESCRIPTIONS = {
    "retrieval_hit": "expected source/page was retrieved",
    "mrr": "rank of first relevant chunk",
    "context_precision": "share of retrieved chunks from expected sources",
    "source_coverage": "share of expected sources retrieved",
    "keyword_recall": "expected answer terms present in the answer",
    "answer_relevance": "answer on topic for the question",
    "faithfulness": "answer supported by retrieved context",
    "citation_correctness": "answer cites an expected source",
    "abstention_correctness": "refuses when unanswerable, answers when answerable",
    "latency": "answer produced within the latency budget",
}

REFUSAL_MARKERS = (
    "couldn't find",
    "could not find",
    "cannot find",
    "can't find",
    "not enough information",
    "insufficient information",
    "no information",
    "does not contain",
    "do not contain",
    "not mentioned",
    "not provided",
    "unable to answer",
    "i don't know",
    "i do not know",
)

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "also", "am",
    "an", "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "done", "down", "during", "each", "few", "for",
    "from", "further", "had", "has", "have", "having", "he", "her", "here",
    "hers", "herself", "him", "himself", "his", "how", "however", "i", "if",
    "in", "into", "is", "it", "its", "itself", "just", "may", "me", "might",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off",
    "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves",
    "out", "over", "own", "same", "shall", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "theirs", "them", "themselves",
    "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would",
    "you", "your", "yours", "yourself", "yourselves",
    # Domain/boilerplate words that say nothing about answer quality.
    "according", "answer", "book", "chapter", "document", "documents",
    "example", "figure", "following", "given", "mention", "mentioned",
    "page", "pages", "paper", "provide", "provided", "section", "source",
    "sources", "table", "text", "use", "used", "using",
}

WORD_RE = re.compile(r"[a-z0-9]+")


# ============================================================
# Text helpers
# ============================================================


def normalize(text: str) -> str:
    """Lowercase text and collapse whitespace/punctuation for matching."""

    return " ".join(WORD_RE.findall(str(text).lower()))


def words(text: str):
    return WORD_RE.findall(str(text).lower())


def stem(word: str) -> str:
    """Very small suffix stripper so ``refund`` matches ``refunds``."""

    for suffix in ("ingly", "edly", "ing", "ies", "es", "ed", "s"):
        if len(word) >= len(suffix) + 4 and word.endswith(suffix):
            if suffix == "ies":
                return word[: -len(suffix)] + "y"
            return word[: -len(suffix)]
    return word


def content_terms(text: str):
    """Return the meaningful, lightly stemmed terms in ``text``."""

    return {
        stem(word)
        for word in words(text)
        if len(word) >= 3 and word not in STOPWORDS and not word.isdigit()
    }


def is_refusal(answer: str) -> bool:
    """Detect an abstention without requiring exact punctuation."""

    cleaned = (
        str(answer)
        .lower()
        .replace("\u2019", "'")
        .replace("\u2018", "'")
    )
    cleaned = " ".join(cleaned.split())
    return any(marker in cleaned for marker in REFUSAL_MARKERS)


def _source_terms(source: str):
    """Filename terms (without extension) that may appear in an answer."""

    return content_terms(Path(str(source)).stem)


# ============================================================
# Case helpers
# ============================================================


def normalize_expected_sources(case):
    """Return expected sources as ``{"source": ..., "page": ...}`` dicts."""

    expected = case.get("expected_sources") or []

    normalized = []

    for item in expected:
        if isinstance(item, str):
            normalized.append({"source": item, "page": None})
        elif isinstance(item, dict) and item.get("source"):
            normalized.append(
                {
                    "source": item["source"],
                    "page": item.get("page"),
                }
            )

    return normalized


def _source_matches(item, expected) -> bool:
    if item.get("source") != expected["source"]:
        return False

    expected_page = expected.get("page")
    return expected_page is None or item.get("page") == expected_page


def expected_abstention(case) -> bool:
    if "expect_abstain" in case:
        return bool(case["expect_abstain"])
    return not bool(case.get("answerable", True))


# ============================================================
# Metrics
# ============================================================


def retrieval_scores(case, context):
    """Hit@k, MRR, context precision, and expected-source coverage."""

    expected = normalize_expected_sources(case)

    if not expected:
        return {
            "retrieval_hit": None,
            "mrr": None,
            "context_precision": None,
            "source_coverage": None,
        }

    matches = [
        any(_source_matches(item, source) for source in expected)
        for item in context or []
    ]

    first_rank = next(
        (rank for rank, matched in enumerate(matches, start=1) if matched),
        None,
    )

    hit = 1.0 if first_rank is not None else 0.0
    mrr = 1.0 / first_rank if first_rank else 0.0
    precision = sum(matches) / len(matches) if matches else 0.0

    covered = sum(
        1
        for source in expected
        if any(_source_matches(item, source) for item in context or [])
    )
    coverage = covered / len(expected)

    return {
        "retrieval_hit": hit,
        "mrr": mrr,
        "context_precision": precision,
        "source_coverage": coverage,
    }


def keyword_recall(answer: str, keywords):
    """Fraction of expected keywords present in the answer."""

    if not keywords:
        return None

    normalized_answer = normalize(answer)

    found = sum(
        1
        for keyword in keywords
        if normalize(keyword) and normalize(keyword) in normalized_answer
    )

    return found / len(keywords)


def answer_relevance(question: str, answer: str):
    """Lexical overlap between the question and the answer.

    This is a cheap deterministic proxy, not a semantic judgment. Use
    ``--judge`` for a model-based score. Refusals are scored by the
    abstention metric instead.
    """

    if is_refusal(answer):
        return None

    question_terms = content_terms(question)
    answer_terms = content_terms(answer)

    if not question_terms or not answer_terms:
        return 0.0

    return len(question_terms & answer_terms) / len(question_terms)


def faithfulness(answer: str, context):
    """Share of answer terms that also occur in the retrieved context.

    Source filenames and page references are ignored because they are expected
    to come from metadata rather than from chunk text.
    """

    if is_refusal(answer) or not answer:
        return None

    context_text = " ".join(item.get("text", "") for item in context or [])

    ignored = set()
    for item in context or []:
        ignored |= _source_terms(item.get("source", ""))

    answer_terms = content_terms(answer) - ignored
    context_terms = content_terms(context_text)

    if not answer_terms:
        return 0.0

    return len(answer_terms & context_terms) / len(answer_terms)


def citation_correctness(case, answer: str, context):
    """Check whether the answer names an expected source.

    The app already prints the retrieved sources after every answer, so this
    metric only looks at whether the generated answer itself acknowledges a
    source. For unanswerable questions, citing a source is a failure and is
    covered by the abstention metric, so the metric is not scored.
    """

    if expected_abstention(case) or is_refusal(answer) or not answer:
        return None

    expected = normalize_expected_sources(case)

    if not expected:
        return None

    normalized_answer = normalize(answer)
    answer_terms = content_terms(answer)

    cited = []

    for source in expected:
        source_terms = _source_terms(source["source"])
        filename = Path(str(source["source"])).stem.replace("_", " ")

        if source_terms:
            matched = bool(source_terms & answer_terms)
        else:
            # Filenames made entirely of stopwords ("about.pdf") have no
            # meaningful terms, so fall back to a literal filename match.
            matched = bool(filename) and normalize(filename) in normalized_answer

        if matched:
            cited.append(source)

    return 1.0 if cited else 0.0


def abstention_correctness(case, answer: str):
    """1 when the answer's refusal behavior matches the case expectation."""

    refused = is_refusal(answer)
    return 1.0 if refused == expected_abstention(case) else 0.0


def latency_score(total_ms: float, max_latency_ms: float):
    if max_latency_ms <= 0:
        return None
    return 1.0 if total_ms <= max_latency_ms else 0.0


def score_case(
    case,
    outcome,
    max_latency_ms=DEFAULT_MAX_LATENCY_MS,
    error=None,
):
    """Score a single RAG answer against a case.

    ``outcome`` is the dictionary returned by ``chat.answer_question``. Metrics
    that do not apply to a case (for example retrieval metrics on an
    unanswerable case) are ``None`` and are excluded from the aggregate.
    """

    answer = outcome.get("answer") or ""
    context = outcome.get("context") or []

    scores = {}
    scores.update(retrieval_scores(case, context))
    scores["keyword_recall"] = keyword_recall(
        answer, case.get("expected_keywords") or []
    )
    scores["answer_relevance"] = answer_relevance(
        case.get("question", ""), answer
    )
    scores["faithfulness"] = faithfulness(answer, context)
    scores["citation_correctness"] = citation_correctness(case, answer, context)
    scores["abstention_correctness"] = abstention_correctness(case, answer)
    scores["latency"] = latency_score(
        outcome.get("total_ms", 0.0), max_latency_ms
    )

    if error or outcome.get("error"):
        scores = {
            metric: (0.0 if scores.get(metric) is not None else None)
            for metric in scores
        }
        scores["abstention_correctness"] = 0.0
        scores["latency"] = 0.0

    return scores


# ============================================================
# Optional LLM judge
# ============================================================

JUDGE_PROMPT = """You are an impartial evaluator for a retrieval-augmented
question answering system. Score the answer on three criteria from 1 to 5.

- relevance: does the answer address the question?
- faithfulness: is every claim in the answer supported by the retrieved context?
- citation: does the answer cite a source/page that actually supports it?
  Score 3 when no citation is given, 1 when citations are wrong.

Return ONLY a JSON object with integer keys "relevance", "faithfulness",
"citation" and a short string "reason". Do not add markdown fences.

Question:
{question}

Answer:
{answer}

Retrieved context:
{context}
"""


def build_judge_prompt(question, answer, context):
    context_text = "\n\n".join(
        f"Source: {item.get('source', 'Unknown')} "
        f"(page {item.get('page', 'Unknown')})\n"
        f"{item.get('text', '')[:1200]}"
        for item in context or []
    )
    return JUDGE_PROMPT.format(
        question=question,
        answer=answer,
        context=context_text,
    )


def parse_judge_response(content: str):
    """Extract and validate the judge's JSON score object."""

    start = content.find("{")
    end = content.rfind("}")

    if start == -1 or end <= start:
        raise ValueError("judge response did not contain a JSON object")

    data = json.loads(content[start : end + 1])

    scores = {}

    for key in ("relevance", "faithfulness", "citation"):
        if key not in data:
            raise ValueError(f"judge response is missing '{key}'")

        value = float(data[key])

        if value < 0 or value > 5:
            raise ValueError(f"judge score for '{key}' is outside 0-5")

        scores[key] = value / 5.0

    scores["reason"] = str(data.get("reason", ""))
    return scores


def judge_case(question, answer, context, model):
    """Ask a local Ollama model to score one answer.

    Returns ``None`` when the judge is unavailable or returns invalid output, so
    the caller can keep the deterministic scores.
    """

    if chat.ollama is None:
        print("Judge skipped: the ollama package is not installed.", file=sys.stderr)
        return None

    response = chat.ollama.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": build_judge_prompt(question, answer, context),
            }
        ],
        options={"temperature": 0},
    )

    return parse_judge_response(response["message"]["content"])


def apply_judge_scores(scores, judged):
    """Replace lexical proxies with the judge scores where they apply."""

    if not judged:
        return scores

    if scores.get("answer_relevance") is not None:
        scores["answer_relevance"] = judged["relevance"]

    if scores.get("faithfulness") is not None:
        scores["faithfulness"] = judged["faithfulness"]

    if scores.get("citation_correctness") is not None:
        scores["citation_correctness"] = judged["citation"]

    return scores


# ============================================================
# Case loading / generation
# ============================================================


def load_cases(path):
    """Load a cases file.

    The file can be a JSON list of cases or an object with a ``cases`` key and
    optional ``thresholds`` and ``max_latency_ms`` settings.
    """

    data = json.loads(Path(path).read_text())

    config = {}

    if isinstance(data, list):
        cases = data
    elif isinstance(data, dict):
        cases = data.get("cases") or []
        config = dict(data.get("config") or {})
    else:
        raise ValueError("cases file must contain a list or an object")

    if not cases:
        raise ValueError(f"no cases found in {path}")

    for index, case in enumerate(cases, start=1):
        if not isinstance(case, dict) or not case.get("question"):
            raise ValueError(f"case {index} is missing a 'question'")
        case.setdefault("id", f"case_{index:02d}")

    return cases, config


def save_cases(path, cases, config=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {"config": config or {}, "cases": cases}
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def _collection_records(collection):
    data = collection.get(include=["documents", "metadatas"])

    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []

    records = []

    for document, metadata in zip(documents, metadatas):
        if not document:
            continue

        metadata = metadata or {}

        records.append(
            {
                "text": document,
                "source": metadata.get("source", "Unknown"),
                "page": metadata.get("page", "Unknown"),
            }
        )

    return records


def _chunk_terms(text, limit=5):
    counts = Counter(
        word
        for word in words(text)
        if len(word) >= 4 and word not in STOPWORDS and not word.isdigit()
    )

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [word for word, _count in ranked[:limit]]


def generate_cases(collection, num_cases=DEFAULT_NUM_CASES):
    """Build exactly ``num_cases`` evaluation cases from the indexed chunks.

    The last case is always unanswerable so the suite checks that the RAG
    abstains instead of hallucinating. When the corpus contains a term shared
    by two sources, one case asks for evidence from both. The remaining cases
    ask about individual indexed chunks. Generating cases from the corpus means
    the suite works against any PDF collection without hand-written questions
    first; ``--write-cases`` saves them for editing.
    """

    if num_cases < 1:
        raise ValueError("num_cases must be at least 1")

    records = _collection_records(collection)

    if not records:
        raise RuntimeError(
            "the collection is empty; run 'python ingest.py' before evaluating"
        )

    answerable_target = num_cases - 1
    cases = []

    multi_case = _build_multi_source_case(records) if answerable_target else None

    if multi_case:
        cases.append(multi_case)

    question_templates = (
        "What does the document say about {term}?",
        "According to {source} page {page}, what is said about {term}?",
        "Summarize what the documents say about {term}.",
        "What information is provided about {term}?",
        "In which context is {term} mentioned?",
    )

    used_questions = {case["question"] for case in cases}
    index = 0

    while len(cases) < answerable_target:
        record = records[index % len(records)]
        terms = _chunk_terms(record["text"])
        term = terms[0] if terms else "the content"
        template = question_templates[
            (index // len(records)) % len(question_templates)
        ]

        question = template.format(
            term=term,
            source=record["source"],
            page=record["page"],
        )

        if question in used_questions:
            question = f"{question} (chunk {index + 1})"

        used_questions.add(question)

        cases.append(
            {
                "id": f"auto_{len(cases) + 1:02d}",
                "question": question,
                "answerable": True,
                "expect_abstain": False,
                "expected_sources": [
                    {
                        "source": record["source"],
                        "page": record["page"],
                    }
                ],
                "expected_keywords": terms[:3],
                "reference_answer": "",
                "notes": "Auto-generated from an indexed chunk.",
            }
        )

        index += 1

    cases.append(
        {
            "id": f"auto_{len(cases) + 1:02d}_unanswerable",
            "question": (
                "What is the warranty period for the ZX-9000 quantum blender?"
            ),
            "answerable": False,
            "expect_abstain": True,
            "expected_sources": [],
            "expected_keywords": [],
            "reference_answer": (
                "I couldn't find the answer in the provided documents."
            ),
            "notes": "Checks that the RAG abstains instead of hallucinating.",
        }
    )

    return cases


def _build_multi_source_case(records):
    """Find a term shared by two sources and require both in retrieval."""

    term_sources = {}

    for record in records:
        for term in _chunk_terms(record["text"], limit=10):
            term_sources.setdefault(term, {}).setdefault(
                record["source"],
                record,
            )

    candidates = [
        (term, sources)
        for term, sources in term_sources.items()
        if len(sources) >= 2
    ]

    if not candidates:
        return None

    term, sources = sorted(candidates, key=lambda item: item[0])[0]

    chosen = [sources[source] for source in sorted(sources)[:2]]

    return {
        "id": "auto_multi_source",
        "question": f"What do the documents say about {term}?",
        "answerable": True,
        "expect_abstain": False,
        "expected_sources": [
            {
                "source": record["source"],
                "page": record["page"],
            }
            for record in chosen
        ],
        "expected_keywords": [term],
        "reference_answer": "",
        "notes": "Auto-generated: requires evidence from two documents.",
    }


# ============================================================
# Evaluation loop
# ============================================================


def evaluate_case(case, collection=None, judge_model=None, max_latency_ms=DEFAULT_MAX_LATENCY_MS):
    """Answer one case and return its scores, answer, sources, and timings."""

    started = time.perf_counter()

    try:
        outcome = chat.answer_question(
            case["question"],
            collection=collection,
            top_k=int(case.get("top_k", chat.TOP_K)),
        )
        error = None
    except Exception as exception:  # Keep going so one failure doesn't stop the suite.
        outcome = {
            "question": case["question"],
            "answer": "",
            "context": [],
            "sources": [],
            "total_ms": (time.perf_counter() - started) * 1000,
            "retrieval_ms": 0.0,
            "generation_ms": 0.0,
        }
        error = f"{type(exception).__name__}: {exception}"

    scores = score_case(
        case,
        outcome,
        max_latency_ms=max_latency_ms,
        error=error,
    )

    judged = None

    if judge_model and not error:
        try:
            judged = judge_case(
                case["question"],
                outcome.get("answer", ""),
                outcome.get("context", []),
                judge_model,
            )
        except Exception as exception:
            print(
                f"Judge failed for {case.get('id', '?')}: "
                f"{type(exception).__name__}: {exception}",
                file=sys.stderr,
            )

    scores = apply_judge_scores(scores, judged)

    return {
        "case": case,
        "answer": outcome.get("answer", ""),
        "sources": outcome.get("sources", []),
        "context": outcome.get("context", []),
        "scores": scores,
        "judge_reason": (judged or {}).get("reason"),
        "timings": {
            "retrieval_ms": outcome.get("retrieval_ms", 0.0),
            "generation_ms": outcome.get("generation_ms", 0.0),
            "total_ms": outcome.get("total_ms", 0.0),
        },
        "error": error,
    }


def aggregate_scores(results):
    """Average every scored metric across all cases."""

    aggregate = {}

    for metric in METRIC_DESCRIPTIONS:
        values = [
            result["scores"][metric]
            for result in results
            if result["scores"].get(metric) is not None
        ]
        aggregate[metric] = sum(values) / len(values) if values else None

    return aggregate


def evaluate_thresholds(aggregate, thresholds):
    gates = {}

    for metric, threshold in thresholds.items():
        score = aggregate.get(metric)

        gates[metric] = {
            "score": score,
            "threshold": threshold,
            "passed": score is not None and score >= threshold,
        }

    return gates


def case_passed(result, thresholds):
    """A case passes when every scored metric meets its threshold."""

    if result.get("error"):
        return False

    return all(
        result["scores"].get(metric) is None
        or result["scores"][metric] >= threshold
        for metric, threshold in thresholds.items()
    )


def run_evaluation(
    cases,
    collection=None,
    thresholds=None,
    judge_model=None,
    max_latency_ms=DEFAULT_MAX_LATENCY_MS,
    limit=None,
    progress=print,
):
    """Run every case, print a summary, and return a JSON-serializable report."""

    thresholds = dict(DEFAULT_THRESHOLDS if thresholds is None else thresholds)

    cases = list(cases)
    if limit:
        cases = cases[:limit]

    results = []

    for index, case in enumerate(cases, start=1):
        progress(
            f"[{index}/{len(cases)}] {case.get('id', '?')}: "
            f"{case['question'][:70]}"
        )

        result = evaluate_case(
            case,
            collection=collection,
            judge_model=judge_model,
            max_latency_ms=max_latency_ms,
        )

        result["passed"] = case_passed(result, thresholds)
        results.append(result)

        failed = [
            metric
            for metric, score in result["scores"].items()
            if score is not None and score < thresholds.get(metric, 0)
        ]

        status = "PASS" if result["passed"] else "FAIL"

        if failed:
            status += f" ({', '.join(failed)})"

        if result.get("error"):
            status += f" error: {result['error']}"

        progress(f"    {status}")

    aggregate = aggregate_scores(results)
    gates = evaluate_thresholds(aggregate, thresholds)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cases_evaluated": len(results),
        "thresholds": thresholds,
        "max_latency_ms": max_latency_ms,
        "judge_model": judge_model,
        "passed": bool(results) and all(gate["passed"] for gate in gates.values()),
        "aggregate": aggregate,
        "gates": gates,
        "results": results,
    }


# ============================================================
# Output
# ============================================================


def print_summary(report):
    print("\n" + "=" * 78)
    print("PER-CASE RESULTS")
    print("=" * 78)

    print(f"{'case':<22}{'status':<8}{'hit':<6}{'mrr':<6}{'faith':<7}{'kw':<6}{'cite':<6}")

    for result in report["results"]:
        scores = result["scores"]

        def fmt(metric):
            value = scores.get(metric)
            return "-" if value is None else f"{value:.2f}"

        status = "PASS" if result["passed"] else "FAIL"
        print(
            f"{result['case'].get('id', '?'):<22}"
            f"{status:<8}"
            f"{fmt('retrieval_hit'):<6}"
            f"{fmt('mrr'):<6}"
            f"{fmt('faithfulness'):<7}"
            f"{fmt('keyword_recall'):<6}"
            f"{fmt('citation_correctness'):<6}"
        )

        if result.get("error"):
            print(f"    error: {result['error']}")

        print(
            f"    {result['timings']['total_ms']:.0f} ms | "
            f"{result['answer'][:90].replace(chr(10), ' ')}"
        )

    print("\n" + "=" * 78)
    print("AGGREGATE SCORES")
    print("=" * 78)
    print(f"{'metric':<24}{'score':<10}{'threshold':<12}{'status':<8}")

    for metric, description in METRIC_DESCRIPTIONS.items():
        gate = report["gates"][metric]
        score = gate["score"]
        score_text = "-" if score is None else f"{score:.2f}"
        status = "PASS" if gate["passed"] else "FAIL"
        print(
            f"{metric:<24}{score_text:<10}{gate['threshold']:<12}{status:<8}"
            f"{description}"
        )

    overall = "PASS" if report["passed"] else "FAIL"
    print(f"\nOverall: {overall}")


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate the PDF RAG pipeline.",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=None,
        help=(
            "JSON cases file. Defaults to evaluation/rag_eval_cases.json when "
            "it exists, otherwise cases are generated from the indexed chunks."
        ),
    )
    parser.add_argument(
        "--num-cases",
        type=int,
        default=DEFAULT_NUM_CASES,
        help="Number of cases to auto-generate (default: 10).",
    )
    parser.add_argument(
        "--write-cases",
        type=Path,
        nargs="?",
        const=DEFAULT_CASES_PATH,
        default=None,
        help="Save the (generated or loaded) cases to this path.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N cases.",
    )
    parser.add_argument(
        "--judge",
        metavar="MODEL",
        default=None,
        help="Score relevance/faithfulness/citations with a local Ollama model.",
    )
    parser.add_argument(
        "--max-latency-ms",
        type=float,
        default=DEFAULT_MAX_LATENCY_MS,
        help=f"Latency budget per case (default: {DEFAULT_MAX_LATENCY_MS}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS_PATH,
        help=f"Where to write JSON results (default: {DEFAULT_RESULTS_PATH}).",
    )
    parser.add_argument(
        "--collection",
        default=chat.COLLECTION_NAME,
        help="Chroma collection to evaluate (default: pdf_documents).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_arguments(argv)

    chat.COLLECTION_NAME = args.collection

    cases = None
    config = {}

    if args.cases is not None:
        cases, config = load_cases(args.cases)
        print(f"Loaded {len(cases)} cases from {args.cases}.")
    elif DEFAULT_CASES_PATH.exists():
        cases, config = load_cases(DEFAULT_CASES_PATH)
        print(f"Loaded {len(cases)} cases from {DEFAULT_CASES_PATH}.")
    else:
        print(
            "No cases file found; generating cases from the indexed chunks."
        )

    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds.update(config.get("thresholds") or {})

    max_latency_ms = float(
        config.get("max_latency_ms", args.max_latency_ms)
    )

    try:
        collection = chat.get_collection()
    except Exception as error:
        print("\nCould not open the document collection:", file=sys.stderr)
        print(f"  {type(error).__name__}: {error}", file=sys.stderr)
        print(
            "\nRun 'python ingest.py' first and make sure chromadb is installed.",
            file=sys.stderr,
        )
        return 2

    if cases is None:
        try:
            cases = generate_cases(collection, num_cases=args.num_cases)
        except RuntimeError as error:
            print(f"\nCould not generate cases: {error}", file=sys.stderr)
            return 2

        print(f"Generated {len(cases)} cases from the collection.")

        if args.write_cases:
            path = save_cases(
                args.write_cases,
                cases,
                {"thresholds": thresholds, "max_latency_ms": max_latency_ms},
            )
            print(f"Wrote cases to {path}.")
    elif args.write_cases:
        path = save_cases(
            args.write_cases,
            cases,
            {"thresholds": thresholds, "max_latency_ms": max_latency_ms},
        )
        print(f"Wrote cases to {path}.")

    report = run_evaluation(
        cases,
        collection=collection,
        thresholds=thresholds,
        judge_model=args.judge,
        max_latency_ms=max_latency_ms,
        limit=args.limit,
    )

    print_summary(report)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote detailed results to {args.output}.")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
