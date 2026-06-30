import json
import math
import re
import unicodedata
from functools import lru_cache
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Union
from urllib.parse import unquote

from sentence_transformers import CrossEncoder

SYNONYM_MAP = {
    "tien san giat": [
        "pre eclampsia",
        "huyet ap cao",
        "dau dau du doi",
        "nhin mo",
        "phu",
        "dau thuong vi",
        "protein nieu",
        "co giat",
    ],
    "dau hieu nguy hiem": [
        "ra mau am dao",
        "dau bung du doi",
        "giam cu dong thai",
        "sot cao",
        "kho tho",
        "dau dau",
    ],
}


def load_jsonl(file_path: Union[str, Path]) -> List[Dict[str, Any]]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    return [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def write_jsonl(file_path: Union[str, Path], rows: List[Dict[str, Any]]) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def normalize_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", text)


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", normalize_text(text))


def maybe_expand_query(query: str) -> str:
    qn = normalize_text(query)
    expanded = [query]
    for key, syns in SYNONYM_MAP.items():
        if key in qn:
            expanded.extend(syns)
    return " ".join(expanded)


def run_vector_search(client, collection: str, query_vec, top_k: int, query_filter):
    if hasattr(client, "query_points"):
        try:
            result = client.query_points(
                collection_name=collection,
                query=query_vec,
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
            )
        except TypeError:
            result = client.query_points(
                collection_name=collection,
                query=query_vec,
                limit=top_k,
                filter=query_filter,
                with_payload=True,
            )
        return getattr(result, "points", result)

    return client.search(
        collection_name=collection,
        query_vector=query_vec,
        limit=top_k,
        query_filter=query_filter,
        with_payload=True,
    )


def minmax_normalize(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    if hi <= lo:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


@lru_cache(maxsize=4)
def load_reranker(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name)


def _candidate_text(candidate: Dict[str, Any]) -> str:
    payload = candidate.get("payload") if isinstance(candidate, dict) else getattr(candidate, "payload", None)
    payload = payload or {}
    title = str(payload.get("title") or "").strip()
    text = str(payload.get("text") or "").strip()
    if title and text:
        return f"{title}\n{text}"
    return title or text


def rerank_candidates(
    query: str,
    candidates: List[Dict[str, Any]],
    model_name: str,
    top_n: int,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    if not candidates or top_n <= 0:
        return candidates

    selected = candidates[: min(len(candidates), top_n)]
    if len(selected) == 1:
        item = dict(selected[0])
        item.setdefault("rerank_score", float(item.get("score", 0.0)))
        item["score"] = float(item.get("score", 0.0))
        return [item]

    reranker = load_reranker(model_name)
    pairs = [(query, _candidate_text(candidate)) for candidate in selected]
    scores = reranker.predict(pairs, batch_size=batch_size, show_progress_bar=False)

    reranked: List[Dict[str, Any]] = []
    for candidate, score in zip(selected, scores):
        item = dict(candidate)
        rerank_score = float(score)
        item["rerank_score"] = rerank_score
        item["score"] = rerank_score
        reranked.append(item)

    reranked.sort(key=lambda x: x["score"], reverse=True)
    return reranked


def apply_doc_diversity(candidates: List[Dict[str, Any]], top_k: int, max_per_doc: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    per_doc = defaultdict(int)

    for c in candidates:
        payload = c.get("payload") if isinstance(c, dict) else getattr(c, "payload", None)
        payload = payload or {}
        doc_id = str(payload.get("doc_id") or "")
        if per_doc[doc_id] >= max_per_doc:
            continue
        out.append(c)
        per_doc[doc_id] += 1
        if len(out) >= top_k:
            break
    return out


def build_bm25_index(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    tokenized_docs: List[List[str]] = []
    doc_freq = defaultdict(int)
    doc_lengths: List[int] = []

    for row in rows:
        tokens = tokenize(row.get("text", ""))
        tokenized_docs.append(tokens)
        doc_lengths.append(len(tokens))
        for term in set(tokens):
            doc_freq[term] += 1

    n_docs = len(rows)
    avg_doc_len = (sum(doc_lengths) / n_docs) if n_docs else 0.0

    return {
        "rows": rows,
        "tokenized_docs": tokenized_docs,
        "doc_freq": dict(doc_freq),
        "n_docs": n_docs,
        "avg_doc_len": avg_doc_len,
    }


def bm25_score_query(index: Dict[str, Any], query: str, k1: float = 1.5, b: float = 0.75):
    q_tokens = tokenize(query)
    if not q_tokens:
        return []

    q_counts = Counter(q_tokens)
    scores = []

    for i, tokens in enumerate(index["tokenized_docs"]):
        if not tokens:
            continue
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0

        for term, qf in q_counts.items():
            df = index["doc_freq"].get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (index["n_docs"] - df + 0.5) / (df + 0.5))
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            denom = freq + k1 * (1 - b + b * dl / max(index["avg_doc_len"], 1e-9))
            score += idf * ((freq * (k1 + 1)) / denom) * qf

        if score > 0:
            scores.append((i, score))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores


def canonical_slug(url: str) -> str:
    if not url:
        return ""
    t = unquote(url.strip()).split("?")[0].split("#")[0].rstrip("/")
    if "/" in t:
        t = t.split("/")[-1]
    t = t.lower().replace(".html", "")
    t = t.replace("–", "-").replace("—", "-")
    t = re.sub(r"[^a-z0-9-]", "-", t)
    t = re.sub(r"-+", "-", t).strip("-")
    return t
