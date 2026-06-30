import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Iterator, Any

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv() -> None:
        return None

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_: Any):
        return iterable


def iter_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def batched(items: List[Any], batch_size: int) -> Iterator[List[Any]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Index RAG chunks into Qdrant")
    parser.add_argument("--input", default="data/processed/rag_chunks_final_for_rag.jsonl")
    parser.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION", "maternity_rag_chunks"))
    parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"))
    parser.add_argument("--device", default=os.getenv("EMBEDDING_DEVICE", "cpu"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate collection")
    args = parser.parse_args()

    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip() or None

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"RAG chunks file not found: {input_path}")

    try:
        from sentence_transformers import SentenceTransformer
        from qdrant_client import QdrantClient, models
    except ImportError as exc:
        raise RuntimeError(
            "Missing indexing dependencies. Install them first, for example: "
            "pip install -r webapp/backend/requirements.txt"
        ) from exc

    print(f"[INFO] Loading embedding model: {args.model} on {args.device}")
    embedder = SentenceTransformer(args.model, device=args.device)

    print(f"[INFO] Reading chunks from: {input_path}")
    raw_records = []
    for rec in iter_jsonl(str(input_path)):
        text = (rec.get("text") or "").strip()
        if not text:
            continue
        rec["text"] = text
        if rec.get("char_len") != len(text):
            rec["char_len"] = len(text)
        raw_records.append(rec)

    if not raw_records:
        raise RuntimeError("No valid chunk records found.")

    print(f"[INFO] Valid chunks: {len(raw_records)}")
    sample_vec = embedder.encode(["test"], normalize_embeddings=True)
    vector_dim = int(sample_vec.shape[1])

    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

    if args.recreate:
        print(f"[INFO] Recreating collection: {args.collection}")
        client.recreate_collection(
            collection_name=args.collection,
            vectors_config=models.VectorParams(
                size=vector_dim,
                distance=models.Distance.COSINE
            ),
        )
    else:
        collections = client.get_collections().collections
        existing_names = {c.name for c in collections}
        if args.collection not in existing_names:
            print(f"[INFO] Creating collection: {args.collection}")
            client.create_collection(
                collection_name=args.collection,
                vectors_config=models.VectorParams(
                    size=vector_dim,
                    distance=models.Distance.COSINE
                ),
            )

    print("[INFO] Indexing...")
    next_id = 1
    for batch in tqdm(list(batched(raw_records, args.batch_size)), desc="Upserting"):
        texts = [x["text"] for x in batch]
        vectors = embedder.encode(texts, normalize_embeddings=True).tolist()

        points = []
        for rec, vec in zip(batch, vectors):
            cleaning = rec.get("cleaning") or {}
            payload = {
                "chunk_id": rec.get("chunk_id"),
                "doc_id": rec.get("doc_id"),
                "chunk_index": rec.get("chunk_index"),
                "text": rec.get("text"),
                "char_len": rec.get("char_len"),
                "source_name": rec.get("source_name"),
                "source_tier": rec.get("source_tier"),
                "url": rec.get("url"),
                "title": rec.get("title"),
                "pub_date": rec.get("pub_date"),
                "crawl_timestamp": rec.get("crawl_timestamp"),
                "source_txt": rec.get("source_txt"),
                "quality_score": cleaning.get("quality_score"),
                "source": rec.get("source_name"),
            }
            points.append(
                models.PointStruct(
                    id=next_id,
                    vector=vec,
                    payload=payload
                )
            )
            next_id += 1

        client.upsert(collection_name=args.collection, points=points, wait=True)

    print("[INFO] Creating payload index fields")
    client.create_payload_index(
        collection_name=args.collection,
        field_name="source_name",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=args.collection,
        field_name="doc_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=args.collection,
        field_name="source_tier",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )

    print("[DONE] Index completed successfully")


if __name__ == "__main__":
    main()
