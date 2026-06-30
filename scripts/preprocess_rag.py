import argparse
import hashlib
import html
import json
import os
import re
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from bs4 import BeautifulSoup
from utils import normalize_text

try:
    import ftfy
except ImportError:
    ftfy = None


BOILERPLATE_PATTERNS = [
    r"^table of contents$",
    r"^muc luc$",
    r"^ban co the quan tam$",
    r"^xem them$",
    r"^doc them$",
    r"^tin lien quan$",
    r"^lien he$",
    r"^hotline",
    r"^fanpage",
    r"^zalo",
    r"^quang cao",
    r"^ban quyen",
    r"^nguon tham khao$",
    r"^tai lieu tham khao$",
    r"^chung toi co the cai thien",
    r"^bai viet nay co nhung thong tin sai lech",
    r"^bai viet nay khong cung cap",
    r"^hay cho chung toi biet thong tin nao chua chinh xac",
    r"^ban khong can in thong tin nay",
    r"^neu ban co cau hoi",
    r"^nhan gi y kien",
    r"^theo doi",
    r"^cai thien nhu the nao$",
]

REFERENCE_NOISE_PATTERNS = [
    r"https?://",
    r"www\.",
    r"\bdoi chieu\b",
    r"\btham khao\b",
    r"\bngay truy cap\b",
    r"\barticle-yoast-faqs\b",
    r"\bfaq\b",
]

MATERNITY_KEYWORDS = [
    "mang thai",
    "thai ky",
    "ba bau",
    "san khoa",
    "phu san",
    "chuyen da",
    "sinh non",
    "sinh con",
    "sau sinh",
    "cho con bu",
    "sua me",
    "thai nhi",
    "kham thai",
    "tien san giat",
    "rau bong non",
    "oi vo",
    "tre so sinh",
]

DEFAULT_HUB_URL_PATTERNS = [
    "/vn/y-hoc-thuong-thuc",
    "/vn/keyword/",
    "/vn/bao-hiem-y-te",
    "/vn/suc-khoe-phu-nu",
    "/vn/khac/",
]

DEFAULT_FORUM_NOISE_PHRASES = [
    "chao em",
    "p cong tac xa hoi",
    "cong tac xa hoi",
    "ket noi voi benh vien tu du",
    "dang nhap",
    "trang chu",
]


@dataclass
class Config:
    input_dir: Path
    output_dir: Path
    min_doc_chars: int
    target_chunk_chars: int
    overlap_sentences: int
    min_chunk_chars: int
    max_chunks_per_doc: int
    maternity_only: bool
    keep_reference_lines: bool
    dedup_hamming_threshold: int
    exclude_url_patterns: List[str]
    drop_hub_urls: bool
    hub_url_patterns: List[str]
    drop_forum_style: bool
    forum_noise_phrases: List[str]
    max_newlines_per_chunk: int


def normalize_for_match(text: str) -> str:
    return normalize_text(text)


def read_text_auto(path: Path) -> str:
    raw = path.read_bytes()

    for enc in ("utf-8", "utf-8-sig"):
        try:
            decoded = raw.decode(enc)
            return try_fix_mojibake(decoded)
        except UnicodeDecodeError:
            pass

    # Fallback for legacy content
    text = raw.decode("latin-1", errors="ignore")
    fixed = try_fix_mojibake(text)
    return fixed


def try_fix_mojibake(text: str) -> str:
    # Heuristic fix for UTF-8 bytes decoded as latin-1/cp1252.
    if ftfy is not None:
        ftfy_candidate = ftfy.fix_text(text)
        suspicious_before = sum(text.count(ch) for ch in ("Ã", "Â", "â€", "ð"))
        suspicious_after = sum(ftfy_candidate.count(ch) for ch in ("Ã", "Â", "â€", "ð"))
        if suspicious_after < suspicious_before:
            text = ftfy_candidate

    suspicious = sum(text.count(ch) for ch in ("Ã", "Â", "â€", "ð"))
    if suspicious == 0:
        return text

    try:
        candidate = text.encode("latin-1", errors="ignore").decode("utf-8", errors="ignore")
    except UnicodeError:
        return text

    # Prefer the candidate only when suspicious artifacts drop materially.
    candidate_suspicious = sum(candidate.count(ch) for ch in ("Ã", "Â", "â€", "ð"))
    if candidate_suspicious <= max(0, suspicious - 2):
        return candidate

    # Secondary attempt for CP1252-like mojibake sequences.
    try:
        candidate2 = text.encode("cp1252", errors="ignore").decode("utf-8", errors="ignore")
        candidate2_suspicious = sum(candidate2.count(ch) for ch in ("Ã", "Â", "â€", "ð"))
        if candidate2_suspicious < candidate_suspicious:
            return candidate2
    except UnicodeError:
        pass

    return text


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t\f\v]+", " ", text)
    text = re.sub(r"\u00a0", " ", text)
    # Keep paragraph breaks, collapse extra blanks.
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def clean_html_and_text(raw_text: str) -> str:
    # Some txt files can still include HTML fragments.
    soup = BeautifulSoup(raw_text, "html.parser")
    text = soup.get_text("\n")
    text = html.unescape(text)
    text = normalize_whitespace(text)
    return text


def looks_like_noise(line: str, keep_reference_lines: bool) -> bool:
    if len(line) <= 2:
        return True

    normalized = normalize_for_match(line.lower())
    normalized = re.sub(r"[^a-z0-9\s]", "", normalized).strip()

    if any(re.search(pattern, normalized) for pattern in REFERENCE_NOISE_PATTERNS):
        if not keep_reference_lines:
            return True

    if not keep_reference_lines and (
        normalized.startswith("http")
        or normalized.startswith("www")
        or "@" in line
    ):
        return True

    for pattern in BOILERPLATE_PATTERNS:
        if re.search(pattern, normalized):
            return True

    if len(line.split()) <= 4 and any(token in normalized for token in ("xem", "them", "doc", "tai", "ngay", "nay")):
        return True

    return False


def filter_lines(text: str, keep_reference_lines: bool) -> str:
    kept: List[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if looks_like_noise(line, keep_reference_lines):
            continue
        kept.append(line)
    return "\n".join(kept)


def is_maternity_related(text: str) -> bool:
    probe = normalize_for_match(text.lower())
    return any(keyword in probe for keyword in MATERNITY_KEYWORDS)


def split_sentences(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def canonicalize_chunk_text(text: str) -> str:
    canonical = normalize_for_match(text.lower())
    canonical = re.sub(r"[^a-z0-9\s]", " ", canonical)
    canonical = re.sub(r"\s+", " ", canonical).strip()
    return canonical


def chunk_by_sentences(
    text: str,
    target_chunk_chars: int,
    overlap_sentences: int,
    min_chunk_chars: int,
    max_chunks: int,
) -> List[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []

    for paragraph in paragraphs:
        sents = split_sentences(paragraph)
        if not sents:
            continue

        start = 0
        while start < len(sents):
            current: List[str] = []
            current_chars = 0
            end = start

            while end < len(sents):
                sent = sents[end]
                if current_chars + len(sent) + 1 > target_chunk_chars and current:
                    break
                current.append(sent)
                current_chars += len(sent) + 1
                end += 1

            candidate = " ".join(current).strip()
            if len(candidate) >= min_chunk_chars:
                chunks.append(candidate)
                if len(chunks) >= max_chunks:
                    return chunks

            if end >= len(sents):
                break

            # Deterministic forward sliding window to avoid duplicate loops.
            window_size = max(1, end - start)
            stride = max(1, window_size - overlap_sentences)
            start += stride

    return chunks


def stable_hash(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def simhash64(text: str) -> int:
    tokens = re.findall(r"\w+", normalize_for_match(text.lower()))
    if not tokens:
        return 0

    vector = [0] * 64
    for token in tokens:
        h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
        for i in range(64):
            bit = (h >> i) & 1
            vector[i] += 1 if bit else -1

    out = 0
    for i, value in enumerate(vector):
        if value > 0:
            out |= 1 << i
    return out


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def load_meta_for_txt(txt_path: Path) -> Dict:
    meta_path = txt_path.with_suffix(".meta.json")
    if not meta_path.exists():
        return {}

    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def is_excluded_url(url: str, patterns: List[str]) -> bool:
    if not url:
        return False
    lower_url = url.lower()
    return any(pat.lower() in lower_url for pat in patterns)


def is_hub_url(url: str, patterns: List[str]) -> bool:
    if not url:
        return False

    normalized = url.lower().rstrip("/")
    return any(p.lower().rstrip("/") in normalized for p in patterns)


def normalized_ascii_for_match(text: str) -> str:
    lowered = normalize_for_match(text.lower())
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def contains_forum_noise(text: str, phrases: List[str]) -> bool:
    probe = normalized_ascii_for_match(text)
    return any(normalized_ascii_for_match(p) in probe for p in phrases)


def contains_boilerplate(text: str) -> bool:
    probe = normalized_ascii_for_match(text)
    return any(re.search(pattern, probe) for pattern in BOILERPLATE_PATTERNS)


def is_noisy_chunk(chunk_text: str, max_newlines_per_chunk: int, forum_noise_phrases: List[str]) -> bool:
    if chunk_text.count("\n") > max_newlines_per_chunk:
        return True
    if contains_forum_noise(chunk_text, forum_noise_phrases):
        return True
    if contains_boilerplate(chunk_text):
        return True
    tokens = re.findall(r"\w+", normalized_ascii_for_match(chunk_text))
    if len(tokens) >= 40:
        unique_ratio = len(set(tokens)) / max(1, len(tokens))
        if unique_ratio < 0.42:
            return True
    return False


def build_doc_record(txt_path: Path, cleaned_text: str, meta: Dict) -> Dict:
    source_name = txt_path.parent.name
    url = meta.get("url", "")
    pub_date = meta.get("pub_date", "")
    title = meta.get("title", "")

    if not title:
        first_line = cleaned_text.split("\n", 1)[0] if cleaned_text else ""
        title = first_line[:180]

    return {
        "doc_id": stable_hash(f"{source_name}|{url}|{txt_path.name}", n=20),
        "source_name": source_name,
        "source_txt": str(txt_path).replace("\\", "/"),
        "url": url,
        "title": title,
        "pub_date": pub_date,
        "crawl_timestamp": meta.get("timestamp"),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "text": cleaned_text,
    }


def iter_txt_files(root: Path) -> Iterable[Path]:
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if name.endswith(".txt"):
                yield Path(dirpath) / name


def preprocess_documents(config: Config) -> Tuple[List[Dict], Dict]:
    docs: List[Dict] = []

    exact_seen: set = set()
    simhash_seen: List[int] = []

    stats: Dict[str, int] = {
        "total_txt_files": 0,
        "kept_docs": 0,
        "dropped_too_short": 0,
        "dropped_non_maternity": 0,
        "dropped_excluded_url": 0,
        "dropped_hub_url": 0,
        "dropped_forum_style_docs": 0,
        "dropped_exact_duplicates": 0,
        "dropped_near_duplicates": 0,
    }

    for txt_path in iter_txt_files(config.input_dir):
        stats["total_txt_files"] += 1

        meta = load_meta_for_txt(txt_path)
        source_url = meta.get("url", "")

        if is_excluded_url(source_url, config.exclude_url_patterns):
            stats["dropped_excluded_url"] += 1
            continue

        if config.drop_hub_urls and is_hub_url(source_url, config.hub_url_patterns):
            stats["dropped_hub_url"] += 1
            continue

        raw_text = read_text_auto(txt_path)
        cleaned = clean_html_and_text(raw_text)
        cleaned = filter_lines(cleaned, keep_reference_lines=config.keep_reference_lines)

        if config.drop_forum_style and contains_forum_noise(cleaned, config.forum_noise_phrases):
            stats["dropped_forum_style_docs"] += 1
            continue

        if len(cleaned) < config.min_doc_chars:
            stats["dropped_too_short"] += 1
            continue

        if config.maternity_only and not is_maternity_related(cleaned):
            stats["dropped_non_maternity"] += 1
            continue

        exact_key = stable_hash(cleaned, n=32)
        if exact_key in exact_seen:
            stats["dropped_exact_duplicates"] += 1
            continue

        this_hash = simhash64(cleaned)
        if any(hamming_distance(this_hash, prev) <= config.dedup_hamming_threshold for prev in simhash_seen):
            stats["dropped_near_duplicates"] += 1
            continue

        exact_seen.add(exact_key)
        simhash_seen.append(this_hash)

        record = build_doc_record(txt_path, cleaned, meta)
        docs.append(record)
        stats["kept_docs"] += 1

    return docs, stats


def build_chunk_records(docs: List[Dict], config: Config) -> Tuple[List[Dict], Dict]:
    chunks: List[Dict] = []
    per_doc_counts: List[int] = []
    global_chunk_seen: set = set()
    dropped_exact_duplicate_chunks = 0
    dropped_noisy_chunks = 0

    for doc in docs:
        doc_chunks = chunk_by_sentences(
            text=doc["text"],
            target_chunk_chars=config.target_chunk_chars,
            overlap_sentences=config.overlap_sentences,
            min_chunk_chars=config.min_chunk_chars,
            max_chunks=config.max_chunks_per_doc,
        )

        kept_for_doc = 0
        for idx, chunk in enumerate(doc_chunks):
            if is_noisy_chunk(
                chunk,
                max_newlines_per_chunk=config.max_newlines_per_chunk,
                forum_noise_phrases=config.forum_noise_phrases,
            ):
                dropped_noisy_chunks += 1
                continue

            canonical_chunk = canonicalize_chunk_text(chunk)
            if not canonical_chunk:
                continue

            canonical_hash = stable_hash(canonical_chunk, n=32)
            if canonical_hash in global_chunk_seen:
                dropped_exact_duplicate_chunks += 1
                continue

            global_chunk_seen.add(canonical_hash)
            chunk_id = stable_hash(f"{doc['doc_id']}|{idx}|{chunk}", n=20)
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc["doc_id"],
                    "chunk_index": idx,
                    "text": chunk,
                    "char_len": len(chunk),
                    "source_name": doc["source_name"],
                    "url": doc["url"],
                    "title": doc["title"],
                    "pub_date": doc["pub_date"],
                    "crawl_timestamp": doc["crawl_timestamp"],
                    "source_txt": doc["source_txt"],
                }
            )
            kept_for_doc += 1

        per_doc_counts.append(kept_for_doc)

    chunk_stats = {
        "total_chunks": len(chunks),
        "dropped_exact_duplicate_chunks": dropped_exact_duplicate_chunks,
        "dropped_noisy_chunks": dropped_noisy_chunks,
        "avg_chunks_per_doc": round(statistics.mean(per_doc_counts), 2) if per_doc_counts else 0,
        "median_chunks_per_doc": round(statistics.median(per_doc_counts), 2) if per_doc_counts else 0,
        "max_chunks_per_doc": max(per_doc_counts) if per_doc_counts else 0,
    }
    return chunks, chunk_stats


def write_jsonl(path: Path, records: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess crawled raw data for RAG indexing.")
    parser.add_argument("--input-dir", default="data/raw", help="Folder containing crawled .txt and .meta.json files")
    parser.add_argument("--output-dir", default="data/processed", help="Output folder for JSONL artifacts")
    parser.add_argument("--min-doc-chars", type=int, default=300, help="Drop documents shorter than this")
    parser.add_argument("--target-chunk-chars", type=int, default=1200, help="Target chunk size by characters")
    parser.add_argument("--overlap-sentences", type=int, default=2, help="Sentence overlap between adjacent chunks")
    parser.add_argument("--min-chunk-chars", type=int, default=250, help="Drop very small chunks")
    parser.add_argument("--max-chunks-per-doc", type=int, default=40, help="Safety cap for huge documents")
    parser.add_argument("--maternity-only", action="store_true", help="Drop docs without maternity-related keywords")
    parser.add_argument(
        "--keep-reference-lines",
        action="store_true",
        help="Keep URL/email/reference lines (default drops them as noise)",
    )
    parser.add_argument(
        "--dedup-hamming-threshold",
        type=int,
        default=3,
        help="Near-duplicate threshold for SimHash hamming distance",
    )
    parser.add_argument(
        "--exclude-url-pattern",
        action="append",
        default=["/static/", "/tag/", "/author/", "/lien-he", "/chinh-sach"],
        help="Exclude docs when source URL contains this substring. Repeatable.",
    )
    parser.add_argument(
        "--keep-hub-urls",
        action="store_true",
        help="Do not drop category/keyword/listing hub URLs.",
    )
    parser.add_argument(
        "--hub-url-pattern",
        action="append",
        default=DEFAULT_HUB_URL_PATTERNS,
        help="Treat URL as hub/list page when this substring appears. Repeatable.",
    )
    parser.add_argument(
        "--keep-forum-style",
        action="store_true",
        help="Do not drop forum/boilerplate conversational documents.",
    )
    parser.add_argument(
        "--forum-noise-phrase",
        action="append",
        default=DEFAULT_FORUM_NOISE_PHRASES,
        help="Drop docs/chunks containing these noisy phrases. Repeatable.",
    )
    parser.add_argument(
        "--max-newlines-per-chunk",
        type=int,
        default=7,
        help="Drop chunks that look like long listings based on newline count.",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Delete existing processed artifacts before writing new ones.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Config(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        min_doc_chars=args.min_doc_chars,
        target_chunk_chars=args.target_chunk_chars,
        overlap_sentences=args.overlap_sentences,
        min_chunk_chars=args.min_chunk_chars,
        max_chunks_per_doc=args.max_chunks_per_doc,
        maternity_only=args.maternity_only,
        keep_reference_lines=args.keep_reference_lines,
        dedup_hamming_threshold=args.dedup_hamming_threshold,
        exclude_url_patterns=args.exclude_url_pattern,
        drop_hub_urls=not args.keep_hub_urls,
        hub_url_patterns=args.hub_url_pattern,
        drop_forum_style=not args.keep_forum_style,
        forum_noise_phrases=args.forum_noise_phrase,
        max_newlines_per_chunk=args.max_newlines_per_chunk,
    )

    if not config.input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {config.input_dir}")

    docs_out = config.output_dir / "rag_documents.jsonl"
    chunks_out = config.output_dir / "rag_chunks.jsonl"
    manifest_out = config.output_dir / "rag_manifest.json"

    if args.clean_output:
        for path in (docs_out, chunks_out, manifest_out):
            if path.exists():
                path.unlink()

    docs, doc_stats = preprocess_documents(config)
    chunks, chunk_stats = build_chunk_records(docs, config)

    write_jsonl(docs_out, docs)
    write_jsonl(chunks_out, chunks)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "input_dir": str(config.input_dir).replace("\\", "/"),
            "output_dir": str(config.output_dir).replace("\\", "/"),
            "min_doc_chars": config.min_doc_chars,
            "target_chunk_chars": config.target_chunk_chars,
            "overlap_sentences": config.overlap_sentences,
            "min_chunk_chars": config.min_chunk_chars,
            "max_chunks_per_doc": config.max_chunks_per_doc,
            "maternity_only": config.maternity_only,
            "keep_reference_lines": config.keep_reference_lines,
            "dedup_hamming_threshold": config.dedup_hamming_threshold,
            "exclude_url_patterns": config.exclude_url_patterns,
            "drop_hub_urls": config.drop_hub_urls,
            "hub_url_patterns": config.hub_url_patterns,
            "drop_forum_style": config.drop_forum_style,
            "forum_noise_phrases": config.forum_noise_phrases,
            "max_newlines_per_chunk": config.max_newlines_per_chunk,
        },
        "doc_stats": doc_stats,
        "chunk_stats": chunk_stats,
        "artifacts": {
            "documents": str(docs_out).replace("\\", "/"),
            "chunks": str(chunks_out).replace("\\", "/"),
        },
    }

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Preprocess Completed ===")
    print(json.dumps(doc_stats, ensure_ascii=False, indent=2))
    print(json.dumps(chunk_stats, ensure_ascii=False, indent=2))
    print(f"Documents JSONL: {docs_out}")
    print(f"Chunks JSONL:    {chunks_out}")
    print(f"Manifest JSON:   {manifest_out}")


if __name__ == "__main__":
    main()
