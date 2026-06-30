# Project Structure

This repository is organized around the thesis pipeline and the local RAG web application.

## Main folders

- `data/`
  - `raw/`: crawled source HTML, text, and metadata.
  - `processed/`: cleaned RAG chunk files. The current RAG file is `rag_chunks_final_for_rag.jsonl`.
  - `sft/`: final supervised fine-tuning data, including train and validation JSONL files.
  - `eval/`: retrieval benchmark files.
  - `pipeline_runs/`: saved pipeline run manifests.

- `scripts/`
  - Standalone data, indexing, querying, training, and evaluation scripts/notebooks used outside the web app.

- `notebooks/`
  - Kaggle/local notebooks for QLoRA training and GGUF export.

- `models/`
  - Local GGUF model files used by llama.cpp / llama-server.

- `webapp/`
  - `backend/`: FastAPI backend, RAG pipeline, LLM client, guard logic, and SQLite runtime storage.
  - `frontend/`: React/Vite chat interface.

- `screenshots/`
  - Project screenshots and evaluation figures used in the report.

- `docs/`
  - Notes, source metadata, figures, and documentation.

- `artifacts/`
  - Exported or compressed artifacts that are useful to keep but not part of the active source tree.

## Root files

- `docker-compose.yml`: local service setup, especially Qdrant.
- `requirements.txt`: top-level Python requirements.
- `.env`: local runtime configuration. This file is intentionally ignored by git.

## Notes

Dependency folders such as `venv/`, `.venv/`, `webapp/backend/.venv/`, and `webapp/frontend/node_modules/` are left in place locally so the current environment can still run. They are ignored by git and can be recreated from requirements files when needed.
