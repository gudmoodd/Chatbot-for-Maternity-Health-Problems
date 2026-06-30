import os
import json
import argparse
from typing import Dict, List, Any

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv() -> None:
        return None

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
from utils import (
    apply_doc_diversity,
    bm25_score_query,
    build_bm25_index,
    maybe_expand_query,
    minmax_normalize,
    rerank_candidates,
    run_vector_search,
)


def load_chunks_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Dense or Hybrid query for Qdrant")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION", "maternity_rag_chunks"))
    parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"))
    parser.add_argument("--source-name", default=None)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--chunks-file", default="data/processed/rag_chunks_final_for_rag.jsonl")
    parser.add_argument("--alpha", type=float, default=0.4)  
    parser.add_argument("--dense-candidates", type=int, default=40)
    parser.add_argument("--lexical-candidates", type=int, default=80)
    parser.add_argument("--max-per-doc", type=int, default=1)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--reranker-model", default=os.getenv("RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"))
    parser.add_argument("--reranker-candidates", type=int, default=20)
    args = parser.parse_args()

    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip() or None

    embedder = SentenceTransformer(args.model)
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

    query_filter = None
    if args.source_name:
        query_filter = models.Filter(
            must=[models.FieldCondition(key="source_name", match=models.MatchValue(value=args.source_name))]
        )

    expanded_query = maybe_expand_query(args.query)
    query_vec = embedder.encode([expanded_query], normalize_embeddings=True)[0].tolist()

    if not args.hybrid:
        hits = run_vector_search(
            client=client,
            collection=args.collection,
            query_vec=query_vec,
            top_k=max(args.top_k, args.reranker_candidates) if args.rerank else args.top_k,
            query_filter=query_filter,
        )
        dense_rows: List[Dict[str, Any]] = []
        for h in hits:
            payload = h.payload or {}
            dense_rows.append({"score": float(getattr(h, "score", 0.0)), "payload": payload})

        if args.rerank:
            dense_rows = rerank_candidates(args.query, dense_rows, args.reranker_model, max(args.top_k, args.reranker_candidates))

        print(f"Query: {args.query}")
        print(f"Mode: dense{' + rerank' if args.rerank else ''}")
        print("=" * 100)
        for i, h in enumerate(dense_rows[: args.top_k], start=1):
            payload = h["payload"] or {}
            preview = (payload.get("text") or "").replace("\n", " ")[:260]
            print(f"[{i}] score={float(h['score']):.4f}")
            print(f"    source={payload.get('source_name')}")
            print(f"    title={payload.get('title')}")
            print(f"    url={payload.get('url')}")
            print(f"    text={preview}...")
            print("-" * 100)
        return

    rows = load_chunks_jsonl(args.chunks_file)
    row_by_chunk = {str(r.get("chunk_id")): r for r in rows if r.get("chunk_id")}
    bm25_index = build_bm25_index(rows)

    dense_hits = run_vector_search(
        client=client,
        collection=args.collection,
        query_vec=query_vec,
        top_k=max(args.top_k, args.dense_candidates),
        query_filter=query_filter,
    )

    dense_scores: Dict[str, float] = {}
    payload_map: Dict[str, Dict[str, Any]] = {}
    for h in dense_hits:
        payload = h.payload or {}
        chunk_id = payload.get("chunk_id")
        if not chunk_id:
            continue
        chunk_id = str(chunk_id)
        dense_scores[chunk_id] = float(h.score)
        payload_map[chunk_id] = payload

    lexical_ranked = bm25_score_query(bm25_index, expanded_query)
    lexical_scores: Dict[str, float] = {}
    for idx, s in lexical_ranked[: args.lexical_candidates]:
        cid = str(rows[idx].get("chunk_id") or "")
        if cid:
            lexical_scores[cid] = s

    dense_norm = minmax_normalize(dense_scores)
    lexical_norm = minmax_normalize(lexical_scores)

    alpha = max(0.0, min(1.0, args.alpha))
    all_ids = set(dense_norm.keys()) | set(lexical_norm.keys())

    merged: List[Dict[str, Any]] = []
    for cid in all_ids:
        d = dense_norm.get(cid, 0.0)
        l = lexical_norm.get(cid, 0.0)
        score = alpha * d + (1.0 - alpha) * l

        payload = payload_map.get(cid)
        if payload is None:
            row = row_by_chunk.get(cid, {})
            payload = {
                "chunk_id": row.get("chunk_id"),
                "doc_id": row.get("doc_id"),
                "text": row.get("text"),
                "source_name": row.get("source_name"),
                "title": row.get("title"),
                "url": row.get("url"),
            }

        merged.append({
            "score": score,
            "dense_score": d,
            "lexical_score": l,
            "payload": payload,
        })

    merged.sort(key=lambda x: x["score"], reverse=True)
    if args.rerank:
        merged = rerank_candidates(args.query, merged, args.reranker_model, max(args.top_k, args.reranker_candidates))
    final_hits = apply_doc_diversity(merged, top_k=args.top_k, max_per_doc=max(1, args.max_per_doc))

    print(f"Query: {args.query}")
    print(f"Expanded query: {expanded_query}")
    mode = f"hybrid alpha={alpha:.2f} max_per_doc={args.max_per_doc} rerank={args.rerank}"
    print(f"Mode: {mode}")
    print("=" * 100)
    for i, h in enumerate(final_hits, start=1):
        payload = h["payload"] or {}
        preview = (payload.get("text") or "").replace("\n", " ")[:260]
        print(f"[{i}] score={h['score']:.4f} dense={h.get('dense_score', 0.0):.4f} lexical={h.get('lexical_score', 0.0):.4f}")
        print(f"    source={payload.get('source_name')}")
        print(f"    title={payload.get('title')}")
        url = payload.get('url')
        slug = url.split('/')[-1] if url else ''
        print(f"    url={url}")
        print(f"    slug={slug}")
        print(f"    text={preview}...")
        print("-" * 100)


if __name__ == "__main__":
    main()
