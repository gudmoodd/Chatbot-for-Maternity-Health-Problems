"""
Generate maternity SFT train/validation JSONL with an LLM API review step.

This script is a reproducible pipeline for the dataset format used in this
project. It reads crawled RAG chunks, sends useful batches to an LLM for
medical-content editing, validates the returned chat samples, and writes:

  - data/sft/qwen25_7b_maternity_lora_train.jsonl
  - data/sft/qwen25_7b_maternity_lora_test_validation.jsonl

It is intentionally transparent: it can generate data through an API, but it
does not claim that any existing files were created by a previous API run.

Example:
  set OPENAI_API_KEY=sk-...
  python scripts/generate_sft_with_llm_api.py ^
    --input data/processed/rag_chunks.jsonl ^
    --train-out data/sft/qwen25_7b_maternity_lora_train.jsonl ^
    --val-out data/sft/qwen25_7b_maternity_lora_test_validation.jsonl ^
    --target-train 1000 ^
    --target-val 125 ^
    --model gpt-4.1-mini

Use --dry-run to inspect chunk filtering without calling the API.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


SYSTEM_MESSAGE = (
    "Bạn là trợ lý thông tin thai sản bằng tiếng Việt. Trả lời ngắn gọn, "
    "dễ hiểu, có dấu câu đầy đủ. Không thay thế bác sĩ, không chẩn đoán, "
    "không kê đơn hoặc hướng dẫn tự điều trị. Khi có dấu hiệu nguy hiểm "
    "trong thai kỳ hoặc sau sinh, hãy khuyên người dùng liên hệ bác sĩ "
    "hoặc đến cơ sở y tế ngay."
)


EDITOR_SYSTEM_PROMPT = """
Bạn là biên tập viên dữ liệu SFT tiếng Việt cho chatbot thai sản.

Nhiệm vụ:
- Đọc các chunk được cung cấp.
- Chỉ tạo sample nếu chunk có thông tin thai sản, sau sinh, sơ sinh, IVF,
  hiếm muộn, dinh dưỡng thai kỳ, khám thai, xét nghiệm, dấu hiệu nguy hiểm
  hoặc chăm sóc mẹ và bé hữu ích.
- Nếu chunk có quảng cáo, CTA, hotline, đặt lịch, bảng giá, tên bệnh viện,
  thông tin dịch vụ hoặc câu chữ marketing, hãy bỏ phần đó.
- Nếu chunk là ca bệnh/câu chuyện riêng của cá nhân, chỉ rút ra kiến thức
  y tế tổng quát; không giữ tên, tuổi, địa chỉ, số điện thoại, ngày tháng
  riêng hoặc chi tiết nhận dạng.
- Không tạo nội dung quá khẳng định, không chẩn đoán, không kê đơn.
- Khi có dấu hiệu nguy hiểm, câu trả lời phải khuyên đi khám/liên hệ bác sĩ.
- Không sao chép nguyên văn dài từ chunk; hãy biên tập thành hỏi đáp tự nhiên.

Yêu cầu output:
- Chỉ trả về JSON hợp lệ, không markdown.
- JSON có dạng: {"samples": [...]}.
- Mỗi sample gồm:
  {
    "source_chunk_ids": ["chunk_id hoặc số dòng nguồn"],
    "question": "câu hỏi người dùng bằng tiếng Việt",
    "answer": "câu trả lời ngắn gọn, an toàn, hữu ích",
    "topic": "chủ đề ngắn"
  }
- Tạo đa dạng câu hỏi, không trùng lặp ý.
- Nếu batch không có thông tin hữu ích, trả {"samples": []}.
""".strip()


PREGNANCY_TERMS = [
    "mang thai",
    "thai kỳ",
    "thai nhi",
    "mẹ bầu",
    "bà bầu",
    "sản phụ",
    "sau sinh",
    "hậu sản",
    "sinh mổ",
    "sinh thường",
    "chuyển dạ",
    "sinh non",
    "vỡ ối",
    "nước ối",
    "nhau thai",
    "cổ tử cung",
    "thai máy",
    "tim thai",
    "khám thai",
    "siêu âm",
    "xét nghiệm",
    "sàng lọc",
    "nipt",
    "chọc ối",
    "tiền sản giật",
    "tiểu đường thai kỳ",
    "đái tháo đường thai kỳ",
    "dinh dưỡng",
    "acid folic",
    "folate",
    "sắt",
    "canxi",
    "cho con bú",
    "sữa mẹ",
    "tắc tia sữa",
    "trầm cảm sau sinh",
    "ivf",
    "iui",
    "chuyển phôi",
    "hiếm muộn",
    "vô sinh",
    "pcos",
    "buồng trứng đa nang",
    "sơ sinh",
    "trẻ sinh non",
]


NOISE_PATTERNS = [
    "Bạn không cần điền thông tin này",
    "Nhấn Gửi ý kiến",
    "Hãy cho chúng tôi biết bài viết",
    "hotline",
    "đặt lịch",
    "khuyến mãi",
    "ưu đãi",
    "bảng giá",
    "giá dịch vụ",
    "chi phí sinh con",
    "đi đẻ hết bao nhiêu tiền",
    "tuyển dụng",
    "hội nghị",
    "khai trương",
    "phong thủy",
    "tử vi",
    "nâng mũi",
    "thẩm mỹ",
    "phẫu thuật mắt",
    "niềng răng",
    "implant",
]


@dataclass
class Chunk:
    line_no: int
    chunk_id: str
    title: str
    text: str
    source_name: str
    url: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate maternity LoRA SFT train/validation data with an LLM API."
    )
    parser.add_argument("--input", default="data/processed/rag_chunks.jsonl")
    parser.add_argument("--train-out", default="data/sft/qwen25_7b_maternity_lora_train.jsonl")
    parser.add_argument("--val-out", default="data/sft/qwen25_7b_maternity_lora_test_validation.jsonl")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--api-url", default=os.getenv("OPENAI_API_URL", "https://api.openai.com/v1/chat/completions"))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--target-train", type=int, default=1000)
    parser.add_argument("--target-val", type=int, default=125)
    parser.add_argument("--chunks-per-call", type=int, default=12)
    parser.add_argument("--samples-per-call", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Append until targets are reached.")
    parser.add_argument("--dry-run", action="store_true", help="Filter chunks and print stats without calling API.")
    parser.add_argument("--sleep", type=float, default=0.5, help="Seconds to sleep between API calls.")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{i}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def has_any(text: str, terms: list[str]) -> bool:
    lower = text.lower()
    return any(term.lower() in lower for term in terms)


def load_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            chunks.append(
                Chunk(
                    line_no=line_no,
                    chunk_id=str(row.get("chunk_id") or line_no),
                    title=norm(row.get("title", "")),
                    text=norm(row.get("text", "")),
                    source_name=str(row.get("source_name", "")),
                    url=str(row.get("url", "")),
                )
            )
    return chunks


def score_chunk(chunk: Chunk) -> int:
    combined = f"{chunk.title} {chunk.text} {chunk.url}".lower()
    score = 0
    score += sum(1 for term in PREGNANCY_TERMS if term.lower() in combined) * 5
    if re.search(r"bác sĩ|chuyên khoa|khuyến cáo|cần đi khám|dấu hiệu|nguy cơ|xét nghiệm|siêu âm", chunk.text, re.I):
        score += 12
    if re.search(r"sốt|ra máu|đau bụng|khó thở|thai máy giảm|vỡ ối|co giật|cấp cứu", chunk.text, re.I):
        score += 8
    if 300 <= len(chunk.text) <= 1600:
        score += 5
    if has_any(combined, NOISE_PATTERNS):
        score -= 20
    if "marrybaby" in chunk.source_name.lower():
        score -= 5
    if re.search(r"phuongchau|phusantrunguong|tudu", chunk.source_name, re.I):
        score += 10
    return score


def select_candidate_chunks(chunks: list[Chunk]) -> list[Chunk]:
    selected = []
    seen_text: set[str] = set()
    for chunk in chunks:
        if not chunk.text or len(chunk.text) < 260:
            continue
        combined = f"{chunk.title} {chunk.text} {chunk.url}"
        if not has_any(combined, PREGNANCY_TERMS):
            continue
        if score_chunk(chunk) < 20:
            continue
        key = chunk.text[:700].lower()
        if key in seen_text:
            continue
        seen_text.add(key)
        selected.append(chunk)
    selected.sort(key=score_chunk, reverse=True)
    return selected


def chunk_batches(chunks: list[Chunk], size: int) -> list[list[Chunk]]:
    return [chunks[i : i + size] for i in range(0, len(chunks), size)]


def build_user_prompt(batch: list[Chunk], samples_per_call: int) -> str:
    payload = []
    for chunk in batch:
        payload.append(
            {
                "line_no": chunk.line_no,
                "chunk_id": chunk.chunk_id,
                "title": chunk.title,
                "source_name": chunk.source_name,
                "url": chunk.url,
                "text": chunk.text[:1800],
            }
        )
    return (
        f"Hãy tạo tối đa {samples_per_call} sample SFT chất lượng cao từ các chunk sau. "
        "Không bắt buộc chunk nào cũng phải tạo sample; ưu tiên chất lượng hơn số lượng.\n\n"
        + json.dumps({"chunks": payload}, ensure_ascii=False)
    )


def call_llm_api(
    api_url: str,
    api_key: str,
    model: str,
    batch: list[Chunk],
    samples_per_call: int,
    temperature: float,
    retries: int = 3,
) -> dict[str, Any]:
    body = {
        "model": model,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": EDITOR_SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(batch, samples_per_call)},
        ],
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.post(api_url, headers=headers, json=body, timeout=120)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)
        except Exception as exc:  # noqa: BLE001 - retry and show final error clearly.
            last_error = exc
            time.sleep(2**attempt)
    raise RuntimeError(f"LLM API failed after {retries} attempts: {last_error}")


def normalize_sample(raw: dict[str, Any], sample_id: str, split: str) -> dict[str, Any] | None:
    question = norm(str(raw.get("question", "")))
    answer = norm(str(raw.get("answer", "")))
    topic = norm(str(raw.get("topic", "thai sản")))[:80] or "thai sản"
    source_chunk_ids = raw.get("source_chunk_ids") or []
    if isinstance(source_chunk_ids, (str, int)):
        source_chunk_ids = [source_chunk_ids]
    source_chunk_ids = [str(x) for x in source_chunk_ids if str(x).strip()]
    if len(question) < 12 or len(answer) < 40:
        return None
    if has_any(question + " " + answer, ["hotline", "đặt lịch", "khuyến mãi", "bảng giá"]):
        return None
    return {
        "id": sample_id,
        "source_chunk_ids": source_chunk_ids,
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        "metadata": {
            "topic": topic,
            "quality": "llm_api_curated",
            "split": split,
        },
    }


def validate_samples(rows: list[dict[str, Any]]) -> None:
    ids: set[str] = set()
    questions: set[str] = set()
    answers: set[str] = set()
    for i, row in enumerate(rows, 1):
        row_id = row.get("id")
        if not row_id or row_id in ids:
            raise ValueError(f"Duplicate or missing id at sample {i}: {row_id}")
        ids.add(row_id)
        messages = row.get("messages")
        if not isinstance(messages, list) or [m.get("role") for m in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"Bad messages schema at sample {row_id}")
        question = norm(messages[1].get("content", ""))
        answer = norm(messages[2].get("content", ""))
        if question in questions:
            raise ValueError(f"Duplicate question: {question}")
        if answer in answers:
            raise ValueError(f"Duplicate answer at sample {row_id}")
        questions.add(question)
        answers.add(answer)
        if row.get("metadata", {}).get("split") not in {"train", "test_validation"}:
            raise ValueError(f"Bad split at sample {row_id}")


def next_numeric_id(existing: list[dict[str, Any]], prefix: str) -> int:
    max_id = 0
    pattern = re.compile(rf"^{re.escape(prefix)}-(\d+)$")
    for row in existing:
        match = pattern.match(str(row.get("id", "")))
        if match:
            max_id = max(max_id, int(match.group(1)))
    return max_id + 1


def main() -> int:
    args = parse_args()
    random.seed(args.seed)

    input_path = Path(args.input)
    train_path = Path(args.train_out)
    val_path = Path(args.val_out)

    chunks = load_chunks(input_path)
    candidates = select_candidate_chunks(chunks)
    print(f"Loaded {len(chunks)} chunks; selected {len(candidates)} candidates.")

    if args.dry_run:
        for chunk in candidates[:10]:
            print(f"- score={score_chunk(chunk):3d} line={chunk.line_no} source={chunk.source_name} title={chunk.title[:90]}")
        return 0

    if not args.api_key:
        print("OPENAI_API_KEY is required unless --dry-run is used.", file=sys.stderr)
        return 2

    existing_train = read_jsonl(train_path) if args.resume else []
    existing_val = read_jsonl(val_path) if args.resume else []
    train_rows = list(existing_train)
    val_rows = list(existing_val)

    prefix = "llm-api"
    next_id = next_numeric_id(train_rows + val_rows, prefix)
    batches = chunk_batches(candidates, args.chunks_per_call)

    for batch_index, batch in enumerate(batches, 1):
        need_train = args.target_train - len(train_rows)
        need_val = args.target_val - len(val_rows)
        if need_train <= 0 and need_val <= 0:
            break

        print(f"Calling LLM for batch {batch_index}/{len(batches)}; need train={need_train}, val={need_val}")
        result = call_llm_api(
            args.api_url,
            args.api_key,
            args.model,
            batch,
            args.samples_per_call,
            args.temperature,
        )
        raw_samples = result.get("samples", [])
        if not isinstance(raw_samples, list):
            print("Skipping malformed API response: samples is not a list.", file=sys.stderr)
            continue

        new_rows: list[dict[str, Any]] = []
        for raw in raw_samples:
            split = "train" if len(train_rows) + sum(r["metadata"]["split"] == "train" for r in new_rows) < args.target_train else "test_validation"
            if split == "test_validation" and len(val_rows) + sum(r["metadata"]["split"] == "test_validation" for r in new_rows) >= args.target_val:
                continue
            row = normalize_sample(raw, f"{prefix}-{next_id:05d}", split)
            if row is None:
                continue
            next_id += 1
            new_rows.append(row)

        train_rows.extend([r for r in new_rows if r["metadata"]["split"] == "train"])
        val_rows.extend([r for r in new_rows if r["metadata"]["split"] == "test_validation"])
        time.sleep(args.sleep)

    validate_samples(train_rows + val_rows)
    write_jsonl(train_path, train_rows[: args.target_train])
    write_jsonl(val_path, val_rows[: args.target_val])

    print(f"Wrote train: {min(len(train_rows), args.target_train)} -> {train_path}")
    print(f"Wrote test_validation: {min(len(val_rows), args.target_val)} -> {val_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
