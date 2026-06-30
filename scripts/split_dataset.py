import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from utils import load_jsonl, write_jsonl


def source_of(row: Dict) -> str:
    cites = row.get("citations") or []
    if cites and isinstance(cites[0], dict):
        return str(cites[0].get("source_name") or "unknown")
    md = row.get("metadata") or {}
    return str(md.get("primary_source") or "unknown")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split QA dataset into train/val/test with source stratification")
    parser.add_argument("--input", default="data/qa/qa_pairs_cleaned.jsonl")
    parser.add_argument("--train", default="data/qa/train.jsonl")
    parser.add_argument("--val", default="data/qa/val.jsonl")
    parser.add_argument("--test", default="data/qa/test.jsonl")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--approved-only", action="store_true")
    args = parser.parse_args()

    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError("train/val/test ratios must sum to 1.0")

    rows = load_jsonl(Path(args.input))
    if args.approved_only:
        rows = [r for r in rows if (r.get("metadata") or {}).get("approved", False)]

    rnd = random.Random(args.seed)
    by_source = defaultdict(list)
    for row in rows:
        by_source[source_of(row)].append(row)

    train, val, test = [], [], []

    for source_rows in by_source.values():
        rnd.shuffle(source_rows)
        n = len(source_rows)
        n_train = int(n * args.train_ratio)
        n_val = int(n * args.val_ratio)

        train.extend(source_rows[:n_train])
        val.extend(source_rows[n_train:n_train + n_val])
        test.extend(source_rows[n_train + n_val:])

    rnd.shuffle(train)
    rnd.shuffle(val)
    rnd.shuffle(test)

    write_jsonl(Path(args.train), train)
    write_jsonl(Path(args.val), val)
    write_jsonl(Path(args.test), test)

    print(f"total={len(rows)}")
    print(f"train={len(train)} val={len(val)} test={len(test)}")
    print(f"approved_only={args.approved_only}")


if __name__ == "__main__":
    main()
