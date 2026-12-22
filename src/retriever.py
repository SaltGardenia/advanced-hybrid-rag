from __future__ import annotations

import hashlib
import logging
import re
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Ensure modern SQLite3 on Linux / Streamlit Community Cloud for ChromaDB
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

try:
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    from langchain_classic.retrievers import EnsembleRetriever

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from src.config import settings
from src.utils import time_execution

if TYPE_CHECKING:
    from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


def compute_adaptive_weights(
    query: str, default_dense: float = 0.5, default_sparse: float = 0.5
) -> tuple[float, float]:
    """Analyzes query characteristics to dynamically balance dense semantic vs. sparse lexical search.

    - Queries with exact numbers, currency, dates, or tabular financial metrics
      tilt toward BM25 sparse lexical search (e.g. 0.3 dense / 0.7 sparse).
    - Conceptual, explanatory, or thematic questions tilt toward Chroma dense vector search
      (e.g. 0.7 dense / 0.3 sparse).
    - General queries retain default configured weights.
    """
    if not query or not str(query).strip():
        return default_dense, default_sparse

    q_lower = query.lower()

    # Numeric, currency, date, and exact metric indicators
    has_numbers = bool(re.search(r"\b\d+(\.\d+)?%?\b", query))
    has_currency = any(sym in query for sym in ["$", "€", "£", "¥", "usd", "eur", "inr"])
    has_quarters = bool(re.search(r"\bq[1-4]\b|\bfy\d{2,4}\b", q_lower))
    has_exact_metrics = bool(
        re.search(
            r"\b(net income|revenue|ebitda|margin|cash|expenses|balance|table|page|row|total|cost|price|shares)\b",
            q_lower,
        )
    )

    # Conceptual, summary, and strategic indicators
    has_conceptual = bool(
        re.search(
            r"\b(why|how|explain|describe|summarize|summary|overview|strategy|outlook|risks|headwinds|implications|analysis)\b",
            q_lower,
        )
    )

    if (has_numbers or has_currency or has_quarters or has_exact_metrics) and not has_conceptual:
        return 0.3, 0.7
    elif has_conceptual and not (has_numbers or has_currency or has_quarters):
        return 0.7, 0.3

    return default_dense, default_sparse


def apply_query_retrieval_settings(retriever: Any, query: str) -> tuple[float, float]:
    """Dynamically updates ensemble weights and reranker top_n for the given query when supported."""
    if settings.ENABLE_ADAPTIVE_RETRIEVAL and query:
        d_weight, s_weight = compute_adaptive_weights(query, settings.DENSE_WEIGHT, settings.SPARSE_WEIGHT)
    else:
        d_weight, s_weight = settings.DENSE_WEIGHT, settings.SPARSE_WEIGHT

    base_retriever = getattr(retriever, "base_retriever", retriever)
    if isinstance(base_retriever, EnsembleRetriever):
        base_retriever.weights = [d_weight, s_weight]

    if hasattr(retriever, "top_n") and isinstance(getattr(retriever, "top_n", None), int):
        retriever.top_n = max(1, int(settings.RERANK_TOP_N))

    compressor = getattr(retriever, "base_compressor", None)
    if compressor is not None and isinstance(getattr(compressor, "top_n", None), int):
        # Preserve enough reranked candidates for hybrid-rerank fusion unless using plain compression
        if isinstance(retriever, HybridFlashrankRetriever):
            compressor.top_n = max(12, int(settings.RERANK_TOP_N) * 3)
        else:
            compressor.top_n = max(1, int(settings.RERANK_TOP_N))

    return d_weight, s_weight


class HybridFlashrankRetriever(BaseRetriever):
    """Combines EnsembleRetriever candidates with FlashRank reranking and RRF rank-prior fusion."""

    base_retriever: Any
    base_compressor: Any
    top_n: int = 4
    rerank_weight: float = 0.70

    @time_execution
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun | None = None
    ) -> list[Document]:
        candidates = list(self.base_retriever.invoke(query))
        if not candidates:
            return []

        pool_size = len(candidates)
        if hasattr(self.base_compressor, "top_n"):
            self.base_compressor.top_n = pool_size

        rank_priors: dict[str, float] = {}
        for idx, doc in enumerate(candidates):
            sig = doc.page_content.strip()[:160]
            if sig not in rank_priors:
                rank_priors[sig] = 1.0 / (1.0 + 0.35 * idx)

        reranked = list(self.base_compressor.compress_documents(candidates, query))
        if not reranked:
            return candidates[: self.top_n]

        scored: list[tuple[float, Document]] = []
        prior_weight = max(0.0, 1.0 - self.rerank_weight)
        for doc in reranked:
            sig = doc.page_content.strip()[:160]
            ce_score = float(doc.metadata.get("relevance_score", getattr(doc, "relevance_score", 0.0)) or 0.0)
            prior = rank_priors.get(sig, 0.0)
            blended = (self.rerank_weight * ce_score) + (prior_weight * prior)
            doc.metadata["cross_encoder_score"] = round(ce_score, 4)
            doc.metadata["relevance_score"] = round(blended, 4)
            try:
                object.__setattr__(doc, "relevance_score", round(blended, 4))
            except Exception:
                pass
            scored.append((blended, doc))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [doc for _, doc in scored[: max(1, int(self.top_n))]]


class BM25RetrieverAdapter(BaseRetriever):
    """A lightweight BM25 retriever with score-based filtering."""

    documents: list[Document]
    k: int = 12

    def __init__(self, documents: Sequence[Document], k: int, **kwargs: Any):
        super().__init__(documents=list(documents), k=max(1, int(k)), **kwargs)
        tokenized_docs = [self._tokenize(doc.page_content) for doc in self.documents]
        object.__setattr__(self, "_bm25", BM25Okapi(tokenized_docs))

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        lower = (text or "").lower()
        base_tokens = re.findall(r"\w+", lower)
        compound_tokens = re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)+%?", lower)
        metric_tokens = re.findall(r"(?:[$€£¥]\d+(?:[.,]\d+)?[kmb]?|\d+(?:\.\d+)?%)", lower)
        return metric_tokens + compound_tokens + base_tokens

    @time_execution
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun | None = None
    ) -> list[Document]:
        if not query or not str(query).strip():
            return []

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        bm25 = getattr(self, "_bm25", None)
        if bm25 is None:
            tokenized_docs = [self._tokenize(doc.page_content) for doc in self.documents]
            bm25 = BM25Okapi(tokenized_docs)
            object.__setattr__(self, "_bm25", bm25)

        scores = bm25.get_scores(tokenized_query)
        scored_pairs = [(idx, score) for idx, score in enumerate(scores) if score > 0.0]
        if not scored_pairs:
            q_set = set(tokenized_query)
            scored_pairs = [
                (idx, 1.0)
                for idx, doc in enumerate(self.documents)
                if q_set.intersection(self._tokenize(doc.page_content))
            ]
        if not scored_pairs:
            return []

        ranked_pairs = sorted(scored_pairs, key=lambda pair: pair[1], reverse=True)[: self.k]
        return [self.documents[idx] for idx, _ in ranked_pairs]


class HybridRetrieverBuilder:
    """Builds a hybrid retriever with FlashRank reranking and isolated collections."""

    _embeddings_cache: HuggingFaceEmbeddings | None = None
    _embeddings_lock = threading.Lock()

    def __init__(self, documents: list[Document], collection_name: str | None = None):
        if not documents:
            raise ValueError("At least one document is required to build the retriever.")
        self.documents = documents

        # Isolate Chroma collection across workspaces and embedding model dimensions
        unique_doc_ids = sorted({str(d.metadata.get("doc_id")) for d in documents if d.metadata.get("doc_id")})
        embed_tag = hashlib.sha256(settings.EMBEDDING_MODEL.encode("utf-8")).hexdigest()[:6]
        if collection_name:
            self.collection_name = collection_name
        elif len(unique_doc_ids) == 1:
            self.collection_name = f"{settings.CHROMA_COLLECTION_NAME}_{unique_doc_ids[0]}_{embed_tag}"
        elif len(unique_doc_ids) > 1:
            combined_hash = hashlib.sha256("|".join(unique_doc_ids).encode("utf-8")).hexdigest()[:16]
            self.collection_name = f"{settings.CHROMA_COLLECTION_NAME}_ws_{combined_hash}_{embed_tag}"
        else:
            self.collection_name = f"{settings.CHROMA_COLLECTION_NAME}_{embed_tag}"

        self.embeddings = self._get_or_create_embeddings()

    @classmethod
    def _get_or_create_embeddings(cls) -> HuggingFaceEmbeddings:
        if cls._embeddings_cache is None:
            with cls._embeddings_lock:
                if cls._embeddings_cache is None:
                    from langchain_huggingface import HuggingFaceEmbeddings

                    cls._embeddings_cache = HuggingFaceEmbeddings(
                        model_name=settings.EMBEDDING_MODEL,
                        model_kwargs={"device": settings.DEVICE},
                        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
                    )
        return cls._embeddings_cache

    def _build_dense_retriever(self):
        """Initializes Chroma Vector Store for semantic search without duplicating existing chunks."""
        from langchain_chroma import Chroma

        persist_dir = str(Path(settings.CHROMA_DB_DIR))
        vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=self.embeddings,
            collection_name=self.collection_name,
        )
        if vectorstore._collection.count() == 0:
            batch_size = 500
            for start_idx in range(0, len(self.documents), batch_size):
                vectorstore.add_documents(self.documents[start_idx : start_idx + batch_size])
        return vectorstore.as_retriever(search_kwargs={"k": settings.DENSE_K})

    def _build_sparse_retriever(self):
        """Initializes a BM25 keyword retriever without deprecated wrappers."""
        return BM25RetrieverAdapter(self.documents, settings.SPARSE_K)

    def _build_fallback_retriever(self, query: str = ""):
        """Builds a hybrid ensemble retriever using static or adaptive weights."""
        dense = self._build_dense_retriever()
        sparse = self._build_sparse_retriever()
        if settings.ENABLE_ADAPTIVE_RETRIEVAL and query:
            d_weight, s_weight = compute_adaptive_weights(query, settings.DENSE_WEIGHT, settings.SPARSE_WEIGHT)
            weights = [d_weight, s_weight]
        else:
            weights = [settings.DENSE_WEIGHT, settings.SPARSE_WEIGHT]
        return EnsembleRetriever(retrievers=[dense, sparse], weights=weights)

    def build_adaptive_ensemble(self, query: str = "") -> EnsembleRetriever:
        """Explicitly builds an EnsembleRetriever with weights tuned to the query characteristics."""
        return self._build_fallback_retriever(query)

    def get_hybrid_reranked_retriever(self) -> Any:
        """Combines dense + sparse retrievers and reranks top candidates with FlashRank."""
        ensemble = self._build_fallback_retriever()

        try:
            from langchain_community.document_compressors.flashrank_rerank import (
                FlashrankRerank,
            )
        except ImportError:
            logger.warning("FlashRank reranker is unavailable; using hybrid fallback retriever.")
            return ensemble

        try:
            from flashrank import Ranker

            FlashrankRerank.model_rebuild(_types_namespace={"Ranker": Ranker})
        except Exception:
            pass

        try:
            compressor = FlashrankRerank(
                model=settings.RERANK_MODEL,
                top_n=min(max(12, settings.RERANK_TOP_N * 3), len(self.documents)),
            )
            hybrid_retriever = HybridFlashrankRetriever(
                base_retriever=ensemble,
                base_compressor=compressor,
                top_n=min(settings.RERANK_TOP_N, len(self.documents)),
            )
            logger.info(
                "Hybrid + FlashRank retriever initialized successfully for collection: %s", self.collection_name
            )
            return hybrid_retriever
        except Exception as exc:  # pragma: no cover - exercised in runtime integration
            logger.warning("FlashRank reranking failed, using hybrid fallback retriever. Error: %s", exc)
            return ensemble
