import os
import argparse
from typing import Dict, List, Any

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv() -> None:
        return None

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from utils import (
    apply_doc_diversity,
    bm25_score_query,
    build_bm25_index,
    load_jsonl,
    maybe_expand_query,
    minmax_normalize,
    rerank_candidates,
    run_vector_search,
)


def hit_match(payload: Dict[str, Any], expected_urls: List[str], expected_doc_ids: List[str]) -> bool:
    url = (payload.get("url") or "").lower()
    doc_id = str(payload.get("doc_id") or "")
    for u in expected_urls:
        if u.lower() in url:
            return True
    if expected_doc_ids and doc_id in expected_doc_ids:
        return True
    return False


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Dense or hybrid retrieval eval")
    parser.add_argument("--eval-file", default="data/eval/retrieval_eval_sample.jsonl")
    parser.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION", "maternity_rag_chunks"))
    parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--show-fail", type=int, default=10)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--chunks-file", default="data/processed/rag_chunks.jsonl")
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--dense-candidates", type=int, default=40)
    parser.add_argument("--lexical-candidates", type=int, default=80)
    parser.add_argument("--max-per-doc", type=int, default=1)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--reranker-model", default=os.getenv("RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"))
    parser.add_argument("--reranker-candidates", type=int, default=20)
    args = parser.parse_args()

    rows = load_jsonl(args.eval_file)
    if not rows:
        raise RuntimeError("Eval file is empty")

    client = QdrantClient(
        url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        api_key=(os.getenv("QDRANT_API_KEY", "").strip() or None),
    )
    embedder = SentenceTransformer(args.model)

    bm25_index = None
    row_by_chunk: Dict[str, Dict[str, Any]] = {}
    if args.hybrid:
        chunk_rows = load_jsonl(args.chunks_file)
        bm25_index = build_bm25_index(chunk_rows)
        row_by_chunk = {str(r.get("chunk_id")): r for r in chunk_rows if r.get("chunk_id")}

    hit = 0
    rr_sum = 0.0
    fails = []

    for row in rows:
        q = row["query"]
        expected_urls = row.get("expected_urls", [])
        expected_doc_ids = row.get("expected_doc_ids", [])

        expanded_query = maybe_expand_query(q) if args.hybrid else q
        qvec = embedder.encode([expanded_query], normalize_embeddings=True)[0].tolist()

        if not args.hybrid:
            hits = run_vector_search(
                client,
                args.collection,
                qvec,
                max(args.k, args.reranker_candidates) if args.rerank else args.k,
                query_filter=None,
            )
            eval_hits = [{"payload": h.payload or {}, "score": float(getattr(h, "score", 0.0))} for h in hits]
            if args.rerank:
                eval_hits = rerank_candidates(q, eval_hits, args.reranker_model, max(args.k, args.reranker_candidates))
        else:
            dense_hits = run_vector_search(
                client,
                args.collection,
                qvec,
                max(args.k, args.dense_candidates),
                query_filter=None,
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
                cid = str(bm25_index["rows"][idx].get("chunk_id") or "")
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
                    src_row = row_by_chunk.get(cid, {})
                    payload = {
                        "chunk_id": src_row.get("chunk_id"),
                        "doc_id": src_row.get("doc_id"),
                        "text": src_row.get("text"),
                        "source_name": src_row.get("source_name"),
                        "title": src_row.get("title"),
                        "url": src_row.get("url"),
                    }

                merged.append({
                    "score": score,
                    "dense_score": d,
                    "lexical_score": l,
                    "payload": payload,
                })

            merged.sort(key=lambda x: x["score"], reverse=True)
            if args.rerank:
                merged = rerank_candidates(q, merged, args.reranker_model, max(args.k, args.reranker_candidates))
            eval_hits = apply_doc_diversity(merged, top_k=args.k, max_per_doc=max(1, args.max_per_doc))

        found = False
        rr = 0.0
        for rank, h in enumerate(eval_hits, start=1):
            payload = h.get("payload") or {}
            if hit_match(payload, expected_urls, expected_doc_ids):
                found = True
                rr = 1.0 / rank
                break

        if found:
            hit += 1
            rr_sum += rr
        else:
            fails.append(row)

    total = len(rows)
    mode = "hybrid" if args.hybrid else "dense"
    if args.rerank:
        mode = f"{mode}+rerank"
    print(f"Mode: {mode}")
    print(f"Total queries: {total}")
    print(f"Recall@{args.k}: {hit / total:.4f}")
    print(f"MRR@{args.k}: {rr_sum / total:.4f}")

    if fails:
        print("")
        print(f"Fails (showing up to {args.show_fail}):")
        for i, row in enumerate(fails[: args.show_fail], start=1):
            safe_query = row['query'].encode("unicode_escape").decode("ascii")
            print(f"{i}. {safe_query}")
            print(f"   expected_urls={row.get('expected_urls', [])}")
            print(f"   expected_doc_ids={row.get('expected_doc_ids', [])}")


if __name__ == "__main__":
    main()
