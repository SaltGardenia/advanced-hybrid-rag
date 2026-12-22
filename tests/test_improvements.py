import json
from unittest.mock import MagicMock

import pytest

from src.ingest import DocumentIngestor
from src.pipeline import QueryCache, RAGPipeline, decompose_query, verify_answer_citations
from src.retriever import apply_query_retrieval_settings, compute_adaptive_weights


def test_load_text_document(tmp_path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Acme Corporation strategic goals for FY2026.", encoding="utf-8")

    ingestor = DocumentIngestor()
    docs = ingestor.load_document(str(txt_file))
    assert len(docs) == 1
    assert "strategic goals" in docs[0].page_content
    assert docs[0].metadata["source_file"] == "notes.txt"
    assert docs[0].metadata["format"] == "txt"


def test_load_csv_document(tmp_path):
    csv_file = tmp_path / "financials.csv"
    csv_file.write_text("Quarter,Revenue,EBITDA\nQ3 2025,$28.4M,$6.2M\nQ4 2025,$31.2M,$7.1M\n", encoding="utf-8")

    ingestor = DocumentIngestor()
    docs = ingestor.load_document(str(csv_file))
    assert len(docs) == 1
    assert "| Quarter | Revenue | EBITDA |" in docs[0].page_content
    assert "$31.2M" in docs[0].page_content
    assert docs[0].metadata["format"] == "csv"


def test_load_documents_skips_duplicate_content(tmp_path):
    original = tmp_path / "report.txt"
    original.write_text("Quarterly revenue was $31.2M.", encoding="utf-8")
    copy = tmp_path / "report-copy.txt"
    copy.write_text("Quarterly revenue was $31.2M.", encoding="utf-8")
    different = tmp_path / "notes.txt"
    different.write_text("A different document.", encoding="utf-8")

    ingestor = DocumentIngestor()
    docs = ingestor.load_documents([str(original), str(copy), str(original), str(different)])

    assert len(docs) == 2
    assert [doc.metadata["source_file"] for doc in docs] == ["report.txt", "notes.txt"]


def test_load_documents_multiple_files(tmp_path):
    f1 = tmp_path / "file1.txt"
    f1.write_text("Content 1", encoding="utf-8")
    f2 = tmp_path / "file2.txt"
    f2.write_text("Content 2", encoding="utf-8")

    ingestor = DocumentIngestor()
    docs = ingestor.load_documents([str(f1), str(f2)])
    assert len(docs) == 2


def test_compute_adaptive_weights_numeric():
    # Numeric / exact metrics query should tilt toward sparse (BM25)
    dense_w, sparse_w = compute_adaptive_weights("What was net revenue in Q4 2025 and total EBITDA of $3.1M?")
    assert sparse_w > dense_w
    assert sparse_w == 0.7
    assert dense_w == 0.3


def test_compute_adaptive_weights_conceptual():
    # Conceptual / explanatory query should tilt toward dense (vector)
    dense_w, sparse_w = compute_adaptive_weights(
        "Explain the high-level strategy, industry headwinds, and operational risks."
    )
    assert dense_w > sparse_w
    assert dense_w == 0.7
    assert sparse_w == 0.3


def test_compute_adaptive_weights_default():
    dense_w, sparse_w = compute_adaptive_weights("General document inquiry.")
    assert dense_w == 0.5
    assert sparse_w == 0.5


def test_query_cache():
    cache = QueryCache(max_size=2)
    doc_id = "doc123"

    sample_res = {"answer": "Net income is $5M", "sources": []}
    cache.set(doc_id, "What is net income?", sample_res)

    # Normalized lookup should match
    hit = cache.get(doc_id, "  what IS NET income?  ")
    assert hit is not None
    assert hit["answer"] == "Net income is $5M"

    # Non-existent query should miss
    assert cache.get(doc_id, "Different question") is None


def test_decompose_query():
    compound_query = "What was Q4 revenue? What were operating risks?"
    parts = decompose_query(compound_query)
    assert len(parts) == 2
    assert "What was Q4 revenue?" in parts[0]
    assert "What were operating risks?" in parts[1]

    single_query = "What was the total revenue?"
    assert decompose_query(single_query) == [single_query]


def test_apply_query_retrieval_settings_updates_ensemble_and_compressor():
    from langchain_core.documents import Document

    from src.retriever import BM25RetrieverAdapter, EnsembleRetriever

    docs = [Document(page_content="Acme Q4 revenue was $12.5M.")]
    bm25_a = BM25RetrieverAdapter(docs, k=2)
    bm25_b = BM25RetrieverAdapter(docs, k=2)
    ensemble = EnsembleRetriever(retrievers=[bm25_a, bm25_b], weights=[0.5, 0.5])

    mock_compressor = MagicMock()
    mock_compressor.top_n = 4
    wrapper = MagicMock()
    wrapper.base_retriever = ensemble
    wrapper.base_compressor = mock_compressor

    d_w, s_w = apply_query_retrieval_settings(wrapper, "What was Q4 2025 total revenue of $12.5M?")
    assert (d_w, s_w) == (0.3, 0.7)
    assert ensemble.weights == [0.3, 0.7]


def test_pipeline_scoped_cache_helper():
    pipeline = object.__new__(RAGPipeline)
    pipeline.doc_id = "doc_cache_test"
    pipeline.cache = QueryCache()

    payload = {"answer": "Cached $12.5M [Page 1].", "sources": [], "retrieved_chunks": [], "query": "Revenue?"}
    pipeline.store_cached_answer("Revenue?", payload)
    hit = pipeline.get_cached_answer("revenue?")
    assert hit is not None
    assert hit["cached"] is True
    assert hit["answer"] == "Cached $12.5M [Page 1]."


def test_score_retrieved_docs_metrics():
    from langchain_core.documents import Document

    from src.evaluate import _score_retrieved_docs

    docs = [
        Document(page_content="Unrelated intro chunk", metadata={"page_number": 1}),
        Document(page_content="Carbon emissions dropped to 420 vs 610.5", metadata={"page_number": 5}),
    ]
    ev_hit, pg_hit, rr = _score_retrieved_docs(docs, ["610.5", "420"], expected_page=5)
    assert ev_hit is True
    assert pg_hit is True
    assert rr == 0.5


def test_public_benchmark_corpora_definitions():
    from src.evaluate import PUBLIC_BENCHMARK_CORPORA

    assert "arxiv_2005_11401" in PUBLIC_BENCHMARK_CORPORA
    assert "rfc9110" in PUBLIC_BENCHMARK_CORPORA
    total_q = sum(len(spec["queries"]) for spec in PUBLIC_BENCHMARK_CORPORA.values())
    assert total_q == 20


def test_query_cache_lru_and_ttl():
    import time

    cache = QueryCache(max_size=2, ttl_seconds=0.05)
    cache.set("d1", "q1", {"answer": "a1"})
    cache.set("d1", "q2", {"answer": "a2"})
    assert cache.get("d1", "q1") == {"answer": "a1"}  # promotes q1 over q2
    cache.set("d1", "q3", {"answer": "a3"})  # should evict q2 (LRU)
    assert cache.get("d1", "q2") is None
    assert cache.get("d1", "q1") == {"answer": "a1"}

    stats = cache.stats()
    assert stats["hits"] == 2
    assert stats["misses"] == 1

    time.sleep(0.08)
    assert cache.get("d1", "q1") is None  # expired via TTL


def test_bm25_preserves_compound_identifiers():
    from langchain_core.documents import Document

    from src.retriever import BM25RetrieverAdapter

    docs = [
        Document(page_content="Section 15.4.9 defines 308 Permanent Redirect semantics."),
        Document(page_content="Section 15 describes general rules for status 4 and 9."),
    ]
    bm25 = BM25RetrieverAdapter(docs, k=1)
    hits = bm25.invoke("Section 15.4.9")
    assert len(hits) == 1
    assert "15.4.9" in hits[0].page_content


def test_score_threshold_filters_low_confidence_chunks(monkeypatch):
    from langchain_core.documents import Document

    from src.config import settings

    high_doc = Document(page_content="High confidence evidence", metadata={"relevance_score": 0.85})
    low_doc = Document(page_content="Weak noisy chunk", metadata={"relevance_score": 0.15})

    pipe = object.__new__(RAGPipeline)
    mock_ret = MagicMock()
    mock_ret.invoke.return_value = [high_doc, low_doc]
    pipe.retriever = mock_ret

    monkeypatch.setattr(settings, "SCORE_THRESHOLD", 0.5)
    filtered = pipe.retrieve_chunks("revenue")
    assert len(filtered) == 1
    assert filtered[0].page_content == "High confidence evidence"


def test_hybrid_flashrank_retriever_blends_rrf_prior_and_ce_score():
    from langchain_core.documents import Document

    from src.retriever import HybridFlashrankRetriever

    d0 = Document(page_content="First ensemble candidate [15.4.9]", metadata={"page_number": 1})
    d1 = Document(page_content="Second candidate", metadata={"page_number": 2})

    mock_ensemble = MagicMock()
    mock_ensemble.invoke.return_value = [d0, d1]

    mock_ce = MagicMock()
    # Suppose cross-encoder gives d1 slightly higher score, while d0 was Rank #1 in RRF
    d0_ce = Document(page_content=d0.page_content, metadata={"page_number": 1, "relevance_score": 0.65})
    d1_ce = Document(page_content=d1.page_content, metadata={"page_number": 2, "relevance_score": 0.72})
    mock_ce.compress_documents.return_value = [d1_ce, d0_ce]

    ret = HybridFlashrankRetriever(base_retriever=mock_ensemble, base_compressor=mock_ce, top_n=2)
    out = ret.invoke("Section 15.4.9")
    assert len(out) == 2
    assert out[0].page_content == d0.page_content  # RRF prior boosts Rank #1 exact candidate above d1
    assert out[0].metadata["relevance_score"] > out[1].metadata["relevance_score"]


def test_load_docx_and_xlsx_documents(tmp_path):
    import zipfile

    docx_path = tmp_path / "memo.docx"
    docx_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        "<w:p><w:r><w:t>Quarterly memo overview.</w:t></w:r></w:p>"
        "<w:tbl>"
        "<w:tr><w:tc><w:p><w:r><w:t>Metric</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Value</w:t></w:r></w:p></w:tc></w:tr>"
        "<w:tr><w:tc><w:p><w:r><w:t>ARR</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>$45M</w:t></w:r></w:p></w:tc></w:tr>"
        "</w:tbl>"
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(docx_path, "w") as zf:
        zf.writestr("word/document.xml", docx_xml)

    xlsx_path = tmp_path / "metrics.xlsx"
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheets><sheet name="Revenue" sheetId="1" r:id="rId1" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/></sheets>'
        "</workbook>"
    )
    sst_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<si><t>Quarter</t></si><si><t>Amount</t></si><si><t>Q4 2025</t></si>"
        "</sst>"
    )
    sheet1_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>12.5</v></c></row>'
        "</sheetData></worksheet>"
    )
    with zipfile.ZipFile(xlsx_path, "w") as zf:
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/sharedStrings.xml", sst_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1_xml)

    ingestor = DocumentIngestor()
    docx_docs = ingestor.load_document(str(docx_path))
    assert len(docx_docs) == 1
    assert "Quarterly memo overview." in docx_docs[0].page_content
    assert "| Metric | Value |" in docx_docs[0].page_content
    assert docx_docs[0].metadata["format"] == "docx"

    xlsx_docs = ingestor.load_document(str(xlsx_path))
    assert len(xlsx_docs) == 1
    assert "Worksheet: Revenue" in xlsx_docs[0].page_content
    assert "| Quarter | Amount |" in xlsx_docs[0].page_content
    assert "12.5" in xlsx_docs[0].page_content
    assert xlsx_docs[0].metadata["format"] == "xlsx"


def test_atomic_table_preserving_chunking_and_neighbors():
    from langchain_core.documents import Document

    table_rows = "\n".join(f"| Item {i} | ${i * 10}M |" for i in range(1, 15))
    text = (
        "Introductory paragraph explaining the methodology in detail.\n\n"
        f"| Metric | Value |\n| --- | --- |\n{table_rows}\n\n"
        "Closing observations regarding fiscal year 2026 planning."
    )
    ingestor = DocumentIngestor(chunk_size=120, chunk_overlap=20)
    chunks = ingestor.chunk_documents([Document(page_content=text, metadata={"source": "report.md", "page": 0})])

    assert len(chunks) >= 3
    table_chunks = [c for c in chunks if "| Item " in c.page_content]
    assert table_chunks
    # Every split table chunk should preserve the Markdown table header
    for tc in table_chunks:
        assert "| Metric | Value |" in tc.page_content
    # Adjacent neighbor snippets should be attached cleanly
    assert "next_chunk_snippet" in chunks[0].metadata
    assert "prev_chunk_snippet" in chunks[-1].metadata


def test_openai_compatible_provider_builds_cleanly(monkeypatch):
    from src.config import settings
    from src.pipeline import OpenAICompatibleChatModel

    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "LLM_BASE_URL", "http://localhost:11434/v1")
    settings.validate_runtime_configuration()

    pipe = object.__new__(RAGPipeline)
    llm = pipe._build_llm()
    assert isinstance(llm, OpenAICompatibleChatModel)
    assert llm.base_url == "http://localhost:11434/v1"


def test_ocr_fallback_skips_gracefully_without_pytesseract(monkeypatch):
    import builtins

    from src.ingest import _ocr_pdf_page

    real_import = builtins.__import__

    def _no_tess(name, *args, **kwargs):
        if name == "pytesseract":
            raise ImportError("No pytesseract")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_tess)
    assert _ocr_pdf_page(MagicMock()) == ""


def test_decompose_query_splits_interrogative_and_preserves_entity_pairs():
    compound = "What was Q4 net revenue and what were the operational risks?"
    parts = decompose_query(compound)
    assert len(parts) == 2
    assert "Q4 net revenue" in parts[0]
    assert "operational risks" in parts[1]

    comma_compound = "What was Q4 net revenue, and how did margins change?"
    comma_parts = decompose_query(comma_compound)
    assert comma_parts == ["What was Q4 net revenue", "how did margins change?"]

    entity_pair = "What was Q4 net revenue and EBITDA margin?"
    assert decompose_query(entity_pair) == [entity_pair]

    boundary_word = "What was Q4 net revenue and whatever followed?"
    assert decompose_query(boundary_word) == [boundary_word]

    whitespace_dos = "What was Q4 net revenue" + (" " * 20000) + "and EBITDA?"
    assert decompose_query(whitespace_dos) == [whitespace_dos]


def test_retrieve_chunks_balances_compound_subqueries(monkeypatch):
    from langchain_core.documents import Document

    from src.config import settings

    pipe = object.__new__(RAGPipeline)

    def _fake_invoke(sub_q: str):
        if "revenue" in sub_q.lower():
            return [
                Document(page_content="Rev chunk 1", metadata={"page_number": 1}),
                Document(page_content="Rev chunk 2", metadata={"page_number": 1}),
                Document(page_content="Rev chunk 3", metadata={"page_number": 1}),
                Document(page_content="Rev chunk 4", metadata={"page_number": 1}),
            ]
        return [
            Document(page_content="Risk chunk 1", metadata={"page_number": 2}),
            Document(page_content="Risk chunk 2", metadata={"page_number": 2}),
        ]

    mock_ret = MagicMock()
    mock_ret.invoke.side_effect = _fake_invoke
    pipe.retriever = mock_ret
    monkeypatch.setattr(settings, "RERANK_TOP_N", 4)

    docs = pipe.retrieve_chunks("What was revenue? What were the risks?")
    contents = [d.page_content for d in docs]
    assert len(contents) == 4
    assert "Rev chunk 1" in contents
    assert "Risk chunk 1" in contents


def test_verify_answer_citations_states():
    sources = [{"file": "report.pdf", "page": 1}, {"file": "report.pdf", "page": 3}]
    ok = verify_answer_citations("Revenue reached $12.5M [Page 1] and EBITDA was 28.5% [Page 3].", sources)
    assert ok["status"] == "verified"
    assert ok["grounded"] is True
    assert ok["valid_pages"] == [1, 3]
    assert ok["unverified_pages"] == []

    bad = verify_answer_citations("Revenue reached $99M [Page 42].", sources)
    assert bad["status"] == "unverified"
    assert bad["grounded"] is False
    assert bad["unverified_pages"] == [42]

    uncited = verify_answer_citations("I cannot find sufficient information.", sources)
    assert uncited["status"] == "uncited"
    assert uncited["grounded"] is False


def test_settings_active_model_and_provider_readiness(monkeypatch):
    from src.config import Settings

    monkeypatch.setenv("GROQ_API_KEY", "")
    s_ollama = Settings(LLM_PROVIDER="ollama", LLM_MODEL="llama3.2", GROQ_API_KEY="")
    assert s_ollama.active_model_name == "llama3.2"
    assert s_ollama.is_provider_configured() is True

    s_groq_missing = Settings(LLM_PROVIDER="groq")
    assert s_groq_missing.GROQ_API_KEY == ""
    assert s_groq_missing.is_provider_configured() is False

    s_compat = Settings(LLM_PROVIDER="openai_compatible", LLM_BASE_URL="http://localhost:8001/v1", LLM_MODEL="qwen2.5")
    assert s_compat.active_model_name == "qwen2.5"
    assert s_compat.is_provider_configured() is True


def test_openai_compatible_chat_model_retries_transient_errors(monkeypatch):
    import httpx
    from langchain_core.messages import HumanMessage

    from src.pipeline import OpenAICompatibleChatModel

    calls = {"post": 0}
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("upstream busy", request=req, response=self)

        def json(self):
            return self._payload

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            calls["post"] += 1
            if calls["post"] == 1:
                return _FakeResp(503, {})
            return _FakeResp(200, {"choices": [{"message": {"content": "Recovered answer [Page 1]."}}]})

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    model = OpenAICompatibleChatModel(
        model_name="llama3.2",
        base_url="http://localhost:11434/v1",
        max_retries=2,
        retry_backoff_seconds=0.0,
    )
    out = model.invoke([HumanMessage(content="Revenue?")])
    assert calls["post"] == 2
    assert "Recovered answer" in out.content


def test_format_docs_respects_max_context_chars(monkeypatch):
    from langchain_core.documents import Document

    from src.config import settings

    monkeypatch.setattr(settings, "MAX_CONTEXT_CHARS", 500)
    monkeypatch.setattr(settings, "ENABLE_PARENT_CONTEXT", False)
    pipe = object.__new__(RAGPipeline)
    docs = [
        Document(page_content="A" * 350, metadata={"page_number": 1, "source_file": "doc.pdf"}),
        Document(page_content="B" * 350, metadata={"page_number": 2, "source_file": "doc.pdf"}),
    ]
    formatted = pipe._format_docs(docs)
    assert "A" * 350 in formatted
    assert "B" * 350 not in formatted


def test_bm25_preserves_currency_and_percent_metrics():
    from langchain_core.documents import Document

    from src.retriever import BM25RetrieverAdapter

    docs = [
        Document(page_content="Operating expenses yielded an EBITDA margin of 28.5% on $12.5M revenue."),
        Document(page_content="Cash reserves rose in Q4 without margin disclosure."),
    ]
    bm25 = BM25RetrieverAdapter(docs, k=1)
    tokens = bm25._tokenize("EBITDA $12.5M 28.5%")
    assert "$12.5m" in tokens
    assert "28.5%" in tokens
    hits = bm25.invoke("$12.5M")
    assert len(hits) == 1
    assert "$12.5M" in hits[0].page_content


def test_load_json_document_formats_records(tmp_path):
    json_file = tmp_path / "accounts.json"
    json_file.write_text(
        '[{"name": "Acme", "revenue": 28400000, "region": "EMEA"}, {"name": "Globex", "revenue": 5100000}]',
        encoding="utf-8",
    )

    ingestor = DocumentIngestor()
    docs = ingestor.load_document(str(json_file))

    assert len(docs) == 1
    content = docs[0].page_content
    assert "name: Acme" in content
    assert "revenue: 28400000" in content
    assert "name: Globex" in content
    assert docs[0].metadata["source_file"] == "accounts.json"
    assert docs[0].metadata["format"] == "json"
    assert docs[0].metadata["record_start"] == 1
    assert docs[0].metadata["record_end"] == 2
    assert docs[0].metadata["total_records"] == 2


def test_load_json_object_is_a_single_record(tmp_path):
    json_file = tmp_path / "config.json"
    json_file.write_text('{"owner": "Acme", "tier": "enterprise"}', encoding="utf-8")

    docs = DocumentIngestor().load_document(str(json_file))

    assert len(docs) == 1
    assert "owner: Acme" in docs[0].page_content
    assert docs[0].metadata["total_records"] == 1


def test_load_jsonl_document_handles_multiline_records(tmp_path):
    jsonl_file = tmp_path / "events.jsonl"
    jsonl_file.write_text(
        "\n".join(['{"event": "signup", "user": "alice"}', "", '{"event": "purchase", "amount": 42}', ""]),
        encoding="utf-8",
    )

    docs = DocumentIngestor().load_document(str(jsonl_file))

    assert len(docs) == 1
    assert "event: signup" in docs[0].page_content
    assert "event: purchase" in docs[0].page_content
    assert docs[0].metadata["format"] == "jsonl"
    assert docs[0].metadata["record_end"] == 2


def test_load_jsonl_groups_records_and_keeps_the_range(tmp_path):
    jsonl_file = tmp_path / "many.jsonl"
    jsonl_file.write_text("\n".join(json.dumps({"id": index}) for index in range(5)), encoding="utf-8")

    ingestor = DocumentIngestor(chunk_size=12, chunk_overlap=0)
    docs = ingestor.load_document(str(jsonl_file))

    assert len(docs) > 1
    assert docs[0].metadata["record_start"] == 1
    assert docs[-1].metadata["record_end"] == 5
    assert all(doc.metadata["total_records"] == 5 for doc in docs)
    assert all(doc.metadata["total_pages"] == len(docs) for doc in docs)
    assert [doc.metadata["record_group"] for doc in docs] == list(range(1, len(docs) + 1))


def test_load_json_rejects_malformed_document(tmp_path):
    json_file = tmp_path / "broken.json"
    json_file.write_text('{"name": "Acme",}', encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON in broken.json"):
        DocumentIngestor().load_document(str(json_file))


def test_load_jsonl_rejects_malformed_line_with_its_number(tmp_path):
    jsonl_file = tmp_path / "broken.jsonl"
    jsonl_file.write_text("\n".join(['{"id": 1}', '{"id": 2', '{"id": 3}']), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON on line 2 of broken.jsonl"):
        DocumentIngestor().load_document(str(jsonl_file))
