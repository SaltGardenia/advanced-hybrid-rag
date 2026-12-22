import json
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from src.evaluate import (
    EvaluationReport,
    compute_citation_score,
    compute_token_overlap,
    evaluate_rag_pipeline,
    format_markdown_table,
    write_markdown_table,
)
from src.evaluate import main as eval_main
from src.pipeline import RAGPipeline


def test_evaluate_empty_test_cases():
    pipe = object.__new__(RAGPipeline)
    report = evaluate_rag_pipeline(pipe, [], use_ragas=False)
    assert isinstance(report, EvaluationReport)
    assert report.total_samples == 0
    assert report.citation_accuracy == 0.0
    assert report.context_coverage == 0.0


def test_evaluate_handles_missing_ragas_gracefully(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _mock_import(name, *args, **kwargs):
        if name in ("ragas", "datasets"):
            raise ImportError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    pipe = object.__new__(RAGPipeline)
    pipe.retrieve_chunks = MagicMock(
        return_value=[Document(page_content="Revenue was $12.5M.", metadata={"page_number": 1, "source_file": "f.pdf"})]
    )
    pipe.stream_answer = MagicMock(return_value=iter(["Revenue was $12.5M [Page 1]."]))

    monkeypatch.setattr(builtins, "__import__", _mock_import)
    report = evaluate_rag_pipeline(
        pipe,
        [{"question": "What was revenue?", "ground_truth": "Revenue was $12.5M."}],
        use_ragas=True,
    )
    assert report.metrics.get("ragas_status") == "skipped_missing_dependencies"
    assert report.citation_accuracy == 1.0


def test_evaluate_cli_compare_writes_json(tmp_path, monkeypatch):
    out_file = tmp_path / "bench.json"
    fake_result = {
        "document": "data/financial_report.pdf",
        "pages": 1,
        "chunks": 2,
        "top_k": 4,
        "queries": 1,
        "results": [
            {
                "strategy": "Dense-Only (Chroma)",
                "evidence_recall": 1.0,
                "page_hit_rate": 1.0,
                "mrr": 1.0,
                "avg_latency_ms": 5.0,
            }
        ],
    }
    monkeypatch.setattr("src.evaluate.compare_retrieval_strategies", lambda pdf, top_k=4: fake_result)
    monkeypatch.setattr(
        "sys.argv", ["src.evaluate", "--compare", "--pdf", "data/financial_report.pdf", "--output", str(out_file)]
    )

    eval_main()
    assert out_file.is_file()
    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert parsed["document"] == "data/financial_report.pdf"
    assert len(parsed["results"]) == 1


def test_compute_citation_and_overlap_edge_cases():
    assert compute_citation_score("No page reference here", ["[Page 1 - doc.pdf]"]) == 0.0
    assert compute_token_overlap("", "") == 1.0
    assert compute_token_overlap("", "non empty") == 0.0


def test_cli_writes_nonfinite_metrics_as_null(tmp_path, monkeypatch):
    output = tmp_path / "evaluation_report.json"
    report = EvaluationReport(
        total_samples=1,
        citation_accuracy=0.5,
        context_coverage=1.0,
        lexical_similarity=0.0,
        metrics={"missing": float("nan"), "valid": 0.75},
        details=[{"scores": [float("inf"), float("-inf"), 0.0], "answer": "NaN"}],
    )
    monkeypatch.setattr("src.pipeline.RAGPipeline", lambda pdf: object())
    monkeypatch.setattr("src.evaluate.evaluate_rag_pipeline", lambda *args, **kwargs: report)
    monkeypatch.setattr("sys.argv", ["src.evaluate", "--output", str(output)])

    eval_main()

    parsed = json.loads(output.read_text(encoding="utf-8"))
    assert parsed["metrics"] == {"missing": None, "valid": 0.75}
    assert parsed["details"] == [{"scores": [None, None, 0.0], "answer": "NaN"}]


def test_format_markdown_table_renders_strategy_rows():
    report = {
        "suite": "public",
        "top_k": 4,
        "total_queries": 20,
        "results": [
            {
                "strategy": "BM25-Only (Lexical)",
                "evidence_recall": 0.5,
                "rank1_hit_rate": 0.25,
                "mrr": 0.3125,
                "avg_latency_ms": 1.5,
                "missed_queries": 10,
            },
            {
                "strategy": "Adaptive Hybrid + FlashRank",
                "evidence_recall": 0.95,
                "rank1_hit_rate": 0.85,
                "mrr": 0.8891,
                "avg_latency_ms": 12.25,
                "missed_queries": 1,
            },
        ],
    }

    table = format_markdown_table(report)
    lines = table.splitlines()

    assert lines[0] == ("| Strategy | Recall@4 | Rank-1 | MRR@4 | Missed Queries | Avg Latency (ms) |")
    assert lines[1] == "|---|---|---|---|---|---|"
    assert lines[2] == "| BM25-Only (Lexical) | 50.00% | 25.00% | 0.3125 | 10 | 1.50 |"
    assert lines[3] == "| Adaptive Hybrid + FlashRank | 95.00% | 85.00% | 0.8891 | 1 | 12.25 |"
    assert len(lines) == 4


def test_format_markdown_table_uses_page_hit_when_rank1_is_absent():
    report = {
        "top_k": 4,
        "results": [
            {
                "strategy": "Dense-Only (Chroma)",
                "evidence_recall": 1.0,
                "page_hit_rate": 1.0,
                "mrr": 1.0,
                "avg_latency_ms": 5.0,
            }
        ],
    }

    table = format_markdown_table(report)

    assert "| Strategy | Recall@4 | Page Hit@4 | MRR@4 | Avg Latency (ms) |" in table
    assert "Rank-1" not in table
    assert "Missed Queries" not in table


def test_format_markdown_table_falls_back_to_metric_rows():
    report = {
        "total_samples": 2,
        "citation_accuracy": 0.75,
        "metrics": {"ragas_status": "skipped_missing_dependencies"},
        "details": [{"question": "ignored"}],
    }

    table = format_markdown_table(report)

    assert table.splitlines()[0] == "| Metric | Value |"
    assert "| citation_accuracy | 75.00% |" in table
    assert "| ragas_status | skipped_missing_dependencies |" in table
    assert "ignored" not in table


def test_format_markdown_table_escapes_pipes_and_missing_values():
    report = {
        "top_k": 3,
        "results": [{"strategy": "BM25 | Lexical", "evidence_recall": 0.5, "avg_latency_ms": None}],
    }

    table = format_markdown_table(report)

    assert r"| BM25 \| Lexical |" in table
    assert "| n/a |" in table


def test_evaluate_cli_compare_writes_markdown(tmp_path, monkeypatch):
    out_file = tmp_path / "bench.json"
    md_file = tmp_path / "report.md"
    fake_result = {
        "document": "data/financial_report.pdf",
        "pages": 1,
        "chunks": 2,
        "top_k": 4,
        "queries": 1,
        "results": [
            {
                "strategy": "Dense-Only (Chroma)",
                "evidence_recall": 1.0,
                "page_hit_rate": 1.0,
                "mrr": 1.0,
                "avg_latency_ms": 5.0,
            }
        ],
    }
    monkeypatch.setattr("src.evaluate.compare_retrieval_strategies", lambda pdf, top_k=4: fake_result)
    monkeypatch.setattr(
        "sys.argv",
        [
            "src.evaluate",
            "--compare",
            "--pdf",
            "data/financial_report.pdf",
            "--output",
            str(out_file),
            "--markdown",
            str(md_file),
        ],
    )

    eval_main()

    assert md_file.is_file()
    table = md_file.read_text(encoding="utf-8")
    assert table.startswith("| Strategy | Recall@4 |")
    assert "| Dense-Only (Chroma) | 100.00% |" in table
    assert json.loads(out_file.read_text(encoding="utf-8"))["results"]


def test_write_markdown_table_returns_the_path(tmp_path):
    target = tmp_path / "nested" / "table.md"

    with pytest.raises(FileNotFoundError):
        write_markdown_table(target, {"results": []})

    target.parent.mkdir()
    written = write_markdown_table(target, {"results": []})

    assert written == target
    assert written.read_text(encoding="utf-8").startswith("| Metric | Value |")
