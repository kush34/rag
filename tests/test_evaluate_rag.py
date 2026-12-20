"""Tests for the RAG evaluation harness.

These tests use a fake Chroma collection and stub out the LLM call, so they run
without Ollama, embeddings, or an indexed PDF collection.
"""

import json

import pytest

import chat
import evaluate_rag


class FakeCollection:
    def __init__(self, records):
        self.records = records

    def get(self, include=None):
        return {
            "documents": [record["text"] for record in self.records],
            "metadatas": [
                {"source": record["source"], "page": record["page"]}
                for record in self.records
            ],
        }

    def query(self, query_embeddings, n_results, include):
        return {
            "documents": [[record["text"] for record in self.records[:n_results]]],
            "metadatas": [
                [
                    {"source": record["source"], "page": record["page"]}
                    for record in self.records[:n_results]
                ]
            ],
            "distances": [[0.1 * index for index in range(len(self.records[:n_results]))]],
        }


@pytest.fixture
def fake_collection():
    return FakeCollection(
        [
            {
                "text": "The refund policy allows returns within thirty days of purchase.",
                "source": "policy.pdf",
                "page": 2,
            },
            {
                "text": "Shipping is free for orders above fifty dollars in the refund program.",
                "source": "shipping.pdf",
                "page": 4,
            },
            {
                "text": "The company was founded in 1998 and is headquartered in Oslo.",
                "source": "about.pdf",
                "page": 1,
            },
        ]
    )


@pytest.fixture(autouse=True)
def stub_pipeline(monkeypatch):
    monkeypatch.setattr(chat, "create_embedding", lambda text: [0.0, 0.0])

    def fake_generate(question, context, model=chat.LLM_MODEL):
        if "warranty" in question.lower():
            return "I couldn't find the answer in the provided documents."
        return "Returns are allowed within thirty days according to policy.pdf."

    monkeypatch.setattr(chat, "generate_answer", fake_generate)


def test_answer_question_returns_metadata(fake_collection):
    result = chat.answer_question(
        "What is the refund policy?",
        collection=fake_collection,
    )

    assert result["answer"]
    assert result["context"]
    assert result["sources"][0]["source"] == "policy.pdf"
    assert result["total_ms"] >= 0


def test_generate_cases_produces_ten_cases(fake_collection):
    cases = evaluate_rag.generate_cases(fake_collection, num_cases=10)

    assert len(cases) == 10
    assert any(case.get("expect_abstain") for case in cases)
    assert any(case["id"] == "auto_multi_source" for case in cases)


def test_retrieval_metrics(fake_collection):
    case = {
        "question": "What is the refund policy?",
        "expected_sources": [{"source": "policy.pdf", "page": 2}],
    }
    context = chat.retrieve_context(
        case["question"],
        collection=fake_collection,
        top_k=3,
    )

    scores = evaluate_rag.retrieval_scores(case, context)

    assert scores["retrieval_hit"] == 1.0
    assert scores["mrr"] == 1.0
    assert scores["context_precision"] == pytest.approx(1 / 3)
    assert scores["source_coverage"] == 1.0


def test_missing_source_scores_zero():
    scores = evaluate_rag.retrieval_scores(
        {"expected_sources": [{"source": "nope.pdf", "page": 9}]},
        [{"source": "policy.pdf", "page": 2, "text": "hello"}],
    )

    assert scores == {
        "retrieval_hit": 0.0,
        "mrr": 0.0,
        "context_precision": 0.0,
        "source_coverage": 0.0,
    }


def test_abstention_and_keywords():
    case = {
        "question": "What is the warranty for the ZX-9000 blender?",
        "answerable": False,
        "expect_abstain": True,
    }

    scores = evaluate_rag.score_case(
        case,
        {
            "answer": "I couldn't find the answer in the provided documents.",
            "context": [],
            "total_ms": 100,
        },
    )

    assert scores["abstention_correctness"] == 1.0
    assert scores["answer_relevance"] is None
    assert scores["faithfulness"] is None
    assert scores["latency"] == 1.0

    assert evaluate_rag.keyword_recall("thirty days", ["thirty", "days"]) == 1.0
    assert evaluate_rag.keyword_recall("thirty days", ["ninety"]) == 0.0


def test_unexpected_refusal_fails_abstention():
    case = {"question": "What is the refund policy?", "answerable": True}

    scores = evaluate_rag.score_case(
        case,
        {"answer": "I don't know.", "context": [], "total_ms": 10},
    )

    assert scores["abstention_correctness"] == 0.0


def test_run_evaluation_reports_and_gates(fake_collection):
    cases = [
        {
            "id": "q1",
            "question": "What is the refund policy?",
            "answerable": True,
            "expected_sources": [{"source": "policy.pdf", "page": 2}],
            "expected_keywords": ["thirty", "days"],
        }
    ]

    report = evaluate_rag.run_evaluation(
        cases,
        collection=fake_collection,
        progress=lambda message: None,
    )

    assert report["cases_evaluated"] == 1
    assert set(report["aggregate"]) == set(evaluate_rag.METRIC_DESCRIPTIONS)
    assert report["results"][0]["case"]["id"] == "q1"
    json.dumps(report)  # The report must be JSON serializable.


def test_evaluation_errors_are_captured(fake_collection, monkeypatch):
    def exploding_generate(question, context, model=chat.LLM_MODEL):
        raise RuntimeError("ollama is down")

    monkeypatch.setattr(chat, "generate_answer", exploding_generate)

    result = evaluate_rag.evaluate_case(
        {"id": "boom", "question": "What is the refund policy?"},
        collection=fake_collection,
    )

    assert "ollama is down" in result["error"]
    assert result["scores"]["abstention_correctness"] == 0.0
    assert result["scores"]["latency"] == 0.0


def test_citation_detects_stopword_only_filename():
    scores = evaluate_rag.score_case(
        {
            "question": "Who founded the company?",
            "answerable": True,
            "expected_sources": [{"source": "about.pdf", "page": 1}],
        },
        {
            "answer": "The company was founded in 1998 (about.pdf, page 1).",
            "context": [
                {
                    "text": "The company was founded in 1998.",
                    "source": "about.pdf",
                    "page": 1,
                }
            ],
            "total_ms": 10,
        },
    )

    assert scores["citation_correctness"] == 1.0


def test_citation_missing_source_scores_zero():
    scores = evaluate_rag.score_case(
        {
            "question": "How long is the refund window?",
            "answerable": True,
            "expected_sources": [{"source": "policy.pdf", "page": 2}],
        },
        {
            "answer": "Returns are allowed within thirty days.",
            "context": [
                {
                    "text": "Returns are allowed within thirty days.",
                    "source": "policy.pdf",
                    "page": 2,
                }
            ],
            "total_ms": 10,
        },
    )

    assert scores["citation_correctness"] == 0.0


def test_parse_judge_response_and_apply():
    judged = evaluate_rag.parse_judge_response(
        '{"relevance": 5, "faithfulness": 4, "citation": 3, "reason": "ok"}'
    )

    assert judged["relevance"] == 1.0
    assert judged["faithfulness"] == pytest.approx(0.8)
    assert judged["citation"] == pytest.approx(0.6)

    scores = {"answer_relevance": 0.1, "faithfulness": 0.2, "citation_correctness": 0.0}
    updated = evaluate_rag.apply_judge_scores(scores, judged)

    assert updated["answer_relevance"] == 1.0
    assert updated["faithfulness"] == pytest.approx(0.8)
    assert updated["citation_correctness"] == pytest.approx(0.6)


def test_parse_judge_response_rejects_bad_output():
    with pytest.raises(ValueError):
        evaluate_rag.parse_judge_response("no json here")

    with pytest.raises(ValueError):
        evaluate_rag.parse_judge_response('{"relevance": 9, "faithfulness": 4, "citation": 3}')


def test_load_cases_accepts_wrapped_config(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            {
                "config": {"thresholds": {"retrieval_hit": 0.9}},
                "cases": [{"question": "What is the refund policy?"}],
            }
        )
    )

    cases, config = evaluate_rag.load_cases(path)

    assert cases[0]["id"] == "case_01"
    assert config["thresholds"]["retrieval_hit"] == 0.9
