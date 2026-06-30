from pathlib import Path
import sys
import json

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.rag import rag


if __name__ == "__main__":
    result = rag.rebuild()
    print(json.dumps(result, ensure_ascii=False, indent=2))