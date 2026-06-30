from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder, SentenceTransformer

from .settings import get_settings


SYNONYM_MAP = {
    "tien san giat": [
        "tiền sản giật",
        "huyết áp cao",
        "đau đầu dữ dội",
        "nhìn mờ",
        "phù",
        "protein niệu",
        "co giật",
    ],
    "dau hieu nguy hiem": [
        "ra máu âm đạo",
        "đau bụng dữ dội",
        "giảm cử động thai",
        "sốt cao",
        "khó thở",
        "đau đầu",
    ],
    "tre kinh": [
        "trễ kinh",
        "chậm kinh",
        "thử thai",
        "que thử thai",
        "beta hCG",
    ],
}


def normalize_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", text)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize_text(text))


def maybe_expand_query(query: str) -> str:
    normalized = normalize_text(query)
    expanded = [query]
    for key, synonyms in SYNONYM_MAP.items():
        if key in normalized:
            expanded.extend(synonyms)
    return " ".join(expanded)


def minmax_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}

    values = list(scores.values())
    low = min(values)
    high = max(values)
    if high <= low:
        return {key: 1.0 for key in scores}

    return {key: (value - low) / (high - low) for key, value in scores.items()}


def build_bm25_index(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tokenized_docs: list[list[str]] = []
    doc_freq: defaultdict[str, int] = defaultdict(int)
    doc_lengths: list[int] = []

    for row in rows:
        tokens = tokenize(row.get("text", ""))
        tokenized_docs.append(tokens)
        doc_lengths.append(len(tokens))
        for term in set(tokens):
            doc_freq[term] += 1

    doc_count = len(rows)
    avg_doc_len = (sum(doc_lengths) / doc_count) if doc_count else 0.0

    return {
        "rows": rows,
        "tokenized_docs": tokenized_docs,
        "doc_freq": dict(doc_freq),
        "doc_count": doc_count,
        "avg_doc_len": avg_doc_len,
    }


def bm25_score_query(index: dict[str, Any], query: str, k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    query_counts = Counter(query_tokens)
    scores: list[tuple[int, float]] = []

    for i, tokens in enumerate(index["tokenized_docs"]):
        if not tokens:
            continue

        term_freq = Counter(tokens)
        doc_len = len(tokens)
        score = 0.0

        for term, query_freq in query_counts.items():
            doc_freq = index["doc_freq"].get(term, 0)
            freq = term_freq.get(term, 0)
            if doc_freq == 0 or freq == 0:
                continue

            idf = math.log(1.0 + (index["doc_count"] - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1 - b + b * doc_len / max(index["avg_doc_len"], 1e-9))
            score += idf * ((freq * (k1 + 1)) / denom) * query_freq

        if score > 0:
            scores.append((i, score))

    scores.sort(key=lambda item: item[1], reverse=True)
    return scores


def _payload_from_row(row: dict[str, Any]) -> dict[str, Any]:
    cleaning = row.get("cleaning") or {}
    return {
        "chunk_id": row.get("chunk_id"),
        "doc_id": row.get("doc_id"),
        "chunk_index": row.get("chunk_index"),
        "text": row.get("text"),
        "char_len": row.get("char_len"),
        "source_name": row.get("source_name"),
        "source_tier": row.get("source_tier"),
        "url": row.get("url"),
        "title": row.get("title"),
        "pub_date": row.get("pub_date"),
        "crawl_timestamp": row.get("crawl_timestamp"),
        "source_txt": row.get("source_txt"),
        "quality_score": cleaning.get("quality_score"),
        "source": row.get("source_name"),
    }


class QdrantRAG:
    def __init__(self):
        self.settings = get_settings()
        self.client: QdrantClient | None = None
        self.embedder: SentenceTransformer | None = None
        self.reranker: CrossEncoder | None = None
        self.chunk_rows: list[dict[str, Any]] | None = None
        self.row_by_chunk_id: dict[str, dict[str, Any]] = {}
        self.bm25_index: dict[str, Any] | None = None

    def load(self) -> None:
        if self.client is None:
            self.client = QdrantClient(
                url=self.settings.QDRANT_URL,
                api_key=(self.settings.QDRANT_API_KEY or None),
            )

        if self.embedder is None:
            self.embedder = SentenceTransformer(
                self.settings.EMBEDDING_MODEL,
                device=self.settings.EMBEDDING_DEVICE,
            )

        if self.settings.RAG_USE_HYBRID and self.bm25_index is None:
            self._load_bm25()

    def _resolve_chunks_file(self) -> Path:
        configured = Path(self.settings.RAG_CHUNKS_FILE)
        project_root = Path(__file__).resolve().parents[3]
        candidates = [
            configured,
            project_root / configured,
            Path.cwd() / configured,
        ]

        for candidate in candidates:
            if candidate.exists():
                return candidate

        raise FileNotFoundError(f"RAG chunks file not found: {self.settings.RAG_CHUNKS_FILE}")

    def _load_bm25(self) -> None:
        chunks_file = self._resolve_chunks_file()
        rows: list[dict[str, Any]] = []

        with chunks_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                text = (row.get("text") or "").strip()
                chunk_id = row.get("chunk_id")
                if not text or not chunk_id:
                    continue
                row["text"] = text
                rows.append(row)

        self.chunk_rows = rows
        self.row_by_chunk_id = {str(row.get("chunk_id")): row for row in rows}
        self.bm25_index = build_bm25_index(rows)
        print(f"[INFO] BM25 RAG index loaded: {len(rows)} chunks from {chunks_file}")

    def _load_reranker(self) -> None:
        if self.reranker is None:
            self.reranker = CrossEncoder(
                self.settings.RAG_RERANKER_MODEL,
                device=self.settings.EMBEDDING_DEVICE,
            )

    def _run_dense_search(self, query: str, query_vec: list[float], limit: int) -> list[dict[str, Any]]:
        assert self.client is not None

        result = self.client.query_points(
            collection_name=self.settings.QDRANT_COLLECTION,
            query=query_vec,
            limit=max(1, limit),
            with_payload=True,
        )
        points = getattr(result, "points", result)

        candidates: list[dict[str, Any]] = []
        for point in points:
            score = float(getattr(point, "score", 0.0))
            payload = getattr(point, "payload", None) or {}
            chunk_id = str(payload.get("chunk_id") or getattr(point, "id", ""))
            text = payload.get(self.settings.PAYLOAD_TEXT_KEY) or payload.get("text") or ""
            if not chunk_id or not text:
                continue
            candidates.append(
                {
                    "payload": payload,
                    "chunk_id": chunk_id,
                    "score": score,
                    "dense_score": score,
                    "bm25_score": 0.0,
                    "hybrid_score": score,
                }
            )

        return candidates

    def _run_hybrid_search(self, query: str, expanded_query: str, dense_candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self.bm25_index is None or self.chunk_rows is None:
            self._load_bm25()

        assert self.bm25_index is not None
        assert self.chunk_rows is not None

        dense_scores: dict[str, float] = {}
        payload_by_id: dict[str, dict[str, Any]] = {}

        for candidate in dense_candidates:
            chunk_id = candidate["chunk_id"]
            dense_scores[chunk_id] = float(candidate.get("dense_score", 0.0))
            payload_by_id[chunk_id] = candidate["payload"]

        bm25_ranked = bm25_score_query(self.bm25_index, expanded_query)
        bm25_scores: dict[str, float] = {}

        for row_index, score in bm25_ranked[: max(1, int(self.settings.RAG_BM25_CANDIDATES))]:
            row = self.chunk_rows[row_index]
            chunk_id = str(row.get("chunk_id") or "")
            if not chunk_id:
                continue
            bm25_scores[chunk_id] = float(score)
            payload_by_id.setdefault(chunk_id, _payload_from_row(row))

        dense_norm = minmax_normalize(dense_scores)
        bm25_norm = minmax_normalize(bm25_scores)

        alpha = max(0.0, min(1.0, float(self.settings.RAG_HYBRID_ALPHA)))
        merged: list[dict[str, Any]] = []

        for chunk_id in set(dense_norm) | set(bm25_norm):
            dense_score = dense_scores.get(chunk_id, 0.0)
            bm25_score = bm25_scores.get(chunk_id, 0.0)
            hybrid_score = alpha * dense_norm.get(chunk_id, 0.0) + (1.0 - alpha) * bm25_norm.get(chunk_id, 0.0)
            merged.append(
                {
                    "payload": payload_by_id.get(chunk_id, {}),
                    "chunk_id": chunk_id,
                    "score": hybrid_score,
                    "dense_score": dense_score,
                    "bm25_score": bm25_score,
                    "hybrid_score": hybrid_score,
                }
            )

        merged.sort(key=lambda item: item["score"], reverse=True)
        return merged

    def _rerank(self, query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not candidates:
            return candidates

        limit = max(1, int(self.settings.RAG_RERANK_CANDIDATES))
        selected = candidates[: min(len(candidates), limit)]
        if len(selected) == 1:
            selected[0]["rerank_score"] = selected[0]["score"]
            return selected

        self._load_reranker()
        assert self.reranker is not None

        pairs = []
        for candidate in selected:
            payload = candidate.get("payload") or {}
            title = str(payload.get("title") or "").strip()
            text = str(payload.get("text") or "").strip()
            candidate_text = f"{title}\n{text}" if title else text
            pairs.append((query, candidate_text))

        scores = self.reranker.predict(pairs, batch_size=8, show_progress_bar=False)
        reranked: list[dict[str, Any]] = []

        for candidate, rerank_score in zip(selected, scores):
            item = dict(candidate)
            item["rerank_score"] = float(rerank_score)
            item["score"] = float(rerank_score)
            reranked.append(item)

        reranked.sort(key=lambda item: item["score"], reverse=True)
        return reranked

    def _apply_doc_diversity(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        top_k = max(1, int(self.settings.RAG_TOP_K))
        max_per_doc = max(1, int(self.settings.RAG_MAX_PER_DOC))
        per_doc: defaultdict[str, int] = defaultdict(int)
        selected: list[dict[str, Any]] = []

        for candidate in candidates:
            payload = candidate.get("payload") or {}
            doc_id = str(payload.get("doc_id") or candidate.get("chunk_id") or "")
            if per_doc[doc_id] >= max_per_doc:
                continue
            selected.append(candidate)
            per_doc[doc_id] += 1
            if len(selected) >= top_k:
                break

        return selected

    def _to_result(self, candidate: dict[str, Any], retrieval_mode: str) -> dict[str, Any] | None:
        payload = candidate.get("payload") or {}

        text = (
            payload.get(self.settings.PAYLOAD_TEXT_KEY)
            or payload.get("text")
            or payload.get("page_content")
            or payload.get("content")
            or ""
        )
        if not text:
            return None

        source = (
            payload.get(self.settings.PAYLOAD_SOURCE_KEY)
            or payload.get("source_name")
            or payload.get("title")
            or payload.get("url")
            or payload.get("metadata", {}).get("source")
            or "qdrant"
        )

        chunk_id = (
            payload.get(self.settings.PAYLOAD_CHUNK_ID_KEY)
            or payload.get("chunk_id")
            or candidate.get("chunk_id")
            or ""
        )

        return {
            "source": source,
            "source_name": payload.get("source_name"),
            "source_tier": payload.get("source_tier"),
            "title": payload.get("title"),
            "url": payload.get("url"),
            "chunk_id": chunk_id,
            "doc_id": payload.get("doc_id"),
            "text": text,
            "score": float(candidate.get("score", 0.0)),
            "dense_score": float(candidate.get("dense_score", 0.0)),
            "bm25_score": float(candidate.get("bm25_score", 0.0)),
            "hybrid_score": float(candidate.get("hybrid_score", 0.0)),
            "rerank_score": candidate.get("rerank_score"),
            "retrieval_mode": retrieval_mode,
        }

    def search(self, query: str) -> list[dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            return []

        self.load()
        assert self.embedder is not None

        expanded_query = maybe_expand_query(query)
        query_vec = self.embedder.encode(
            [expanded_query],
            normalize_embeddings=True,
        )[0].tolist()

        candidate_limit = (
            max(int(self.settings.RAG_TOP_K), int(self.settings.RAG_DENSE_CANDIDATES))
            if (self.settings.RAG_USE_HYBRID or self.settings.RAG_USE_RERANK)
            else int(self.settings.RAG_TOP_K)
        )

        dense_candidates = self._run_dense_search(query, query_vec, candidate_limit)

        if self.settings.RAG_USE_HYBRID:
            candidates = self._run_hybrid_search(query, expanded_query, dense_candidates)
            retrieval_mode = "hybrid"
        else:
            candidates = [
                candidate for candidate in dense_candidates
                if float(candidate.get("dense_score", 0.0)) >= float(self.settings.RAG_MIN_SCORE)
            ]
            retrieval_mode = "dense"

        if self.settings.RAG_USE_RERANK:
            candidates = self._rerank(query, candidates)
            retrieval_mode = f"{retrieval_mode}+rerank"

        candidates = self._apply_doc_diversity(candidates)

        results: list[dict[str, Any]] = []
        for candidate in candidates:
            result = self._to_result(candidate, retrieval_mode)
            if result is not None:
                results.append(result)

        return results

    def _score_label(self, result: dict[str, Any]) -> str:
        if not self.settings.RAG_DEBUG_SCORES:
            return ""

        parts = [f"mode={result.get('retrieval_mode', 'dense')}"]
        if result.get("dense_score"):
            parts.append(f"dense={float(result['dense_score']):.3f}")
        if result.get("bm25_score"):
            parts.append(f"bm25={float(result['bm25_score']):.3f}")
        if result.get("hybrid_score"):
            parts.append(f"hybrid={float(result['hybrid_score']):.3f}")
        if result.get("rerank_score") is not None:
            parts.append(f"rerank={float(result['rerank_score']):.3f}")

        return " (" + ", ".join(parts) + ")"

    def format_context(self, results: list[dict[str, Any]]) -> tuple[str, str]:
        if not results:
            return (
                "Không có ngữ cảnh RAG phù hợp.",
                "Không có nguồn RAG phù hợp.",
            )

        context_blocks: list[str] = []
        source_lines: list[str] = []

        max_chars_per_chunk = 360

        for i, result in enumerate(results, start=1):
            source = result.get("source_name") or result.get("source") or "unknown"
            title = result.get("title") or ""

            text = (result.get("text") or "").replace("\n", " ").strip()
            if len(text) > max_chars_per_chunk:
                text = text[:max_chars_per_chunk].rstrip() + "..."

            context_blocks.append(f"[R{i}] {text}")

            clean_title = title.replace("\n", " ").strip()
            if len(clean_title) > 90:
                clean_title = clean_title[:90].rstrip() + "..."

            source_label = f"{source} - {clean_title}" if clean_title else source
            source_lines.append(f"[R{i}] {source_label}{self._score_label(result)}")

        rag_context = "\n\n".join(context_blocks)
        sources_text = "\n".join(source_lines)

        return rag_context, sources_text

    def rebuild(self) -> str:
        return (
            "Qdrant RAG không rebuild trực tiếp trong webapp. "
            "Hãy chạy script index ngoài terminal, ví dụ: "
            "python scripts\\index_qdrant.py --input data\\processed\\rag_chunks_final_for_rag.jsonl "
            "--collection maternity_rag_chunks --recreate"
        )


rag = QdrantRAG()
