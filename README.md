# Vietnamese Maternity RAG Chatbot Thesis

This repository contains a thesis prototype for a Vietnamese maternity-information chatbot. The system combines:

- cleaned Vietnamese maternity data;
- Qdrant-based RAG retrieval;
- BGE-M3 dense embeddings;
- BM25 hybrid search;
- BGE cross-encoder reranking;
- a locally served Qwen2.5 7B GGUF model;
- FastAPI backend;
- React/Vite frontend;
- SQLite chat history.

The project is a research prototype for thesis demonstration. It is not a clinical product and does not replace professional medical advice.

## 1. Current Project Structure

```text
D:\thesis
|-- artifacts/
|   +-- archives/
|-- data/
|   |-- raw/
|   |-- processed/
|   |-- sft/
|   |-- eval/
|   +-- pipeline_runs/
|-- docs/
|-- models/
|-- notebooks/
|-- screenshots/
|-- scripts/
|-- webapp/
|   |-- backend/
|   +-- frontend/
|-- docker-compose.yml
|-- requirements.txt
+-- README.md
```

Important final data files:

```text
data/processed/rag_chunks_final_for_rag.jsonl
data/sft/qwen25_7b_maternity_lora_train.jsonl
data/sft/qwen25_7b_maternity_lora_test_validation.jsonl
```

Current local model:

```text
models/Qwen2.5-7B-Instruct.Q4_K_M.gguf
```

## 2. Requirements

Recommended environment:

- Windows + PowerShell / VSCode terminal;
- Docker Desktop;
- Python 3.10 or newer;
- Node.js and npm;
- llama.cpp Vulkan build extracted at:

```text
D:\llama.cpp-vulkan
```

The README uses the paths currently used on this machine:

```text
Project:      D:\thesis
llama.cpp:    D:\llama.cpp-vulkan
GGUF model:   D:\thesis\models\Qwen2.5-7B-Instruct.Q4_K_M.gguf
```

## 2.1 Install Dependencies from a Fresh Clone

After cloning the repository, install Python and Node dependencies.

Backend dependencies:

```powershell
cd D:\thesis\webapp\backend
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Top-level script dependencies:

```powershell
cd D:\thesis
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Frontend dependencies:

```powershell
cd D:\thesis\webapp\frontend
npm install
```

The repository intentionally does not include installed libraries such as `node_modules`, `.venv`, `venv`, or backend virtual environments.

## 2.2 Download the GGUF Model from Hugging Face

The repository intentionally does not include the local GGUF model because it is too large for GitHub. Download the model from Hugging Face and place it in `models/`.

Install the Hugging Face CLI:

```powershell
cd D:\thesis
.\.venv\Scripts\python.exe -m pip install -U huggingface_hub
```

Login if the model repository is private:

```powershell
.\.venv\Scripts\huggingface-cli.exe login
```

Download the GGUF file:

```powershell
.\.venv\Scripts\huggingface-cli.exe download gudmood/qwen25-7b-maternity-gguf `
  Qwen2.5-7B-Instruct.Q4_K_M.gguf `
  --local-dir models
```

After download, confirm this file exists:

```text
models/Qwen2.5-7B-Instruct.Q4_K_M.gguf
```

If your Hugging Face repository or filename is different, keep the same idea: download the `.gguf` file into `models/`, then update the llama-server command in this README to point to that file.

## 3. Start Qdrant

Open PowerShell:

```powershell
cd D:\thesis
docker compose up -d
```

Check Qdrant:

```powershell
docker ps
```

Qdrant should expose:

```text
http://localhost:6333
```

## 4. Install Python Dependencies

For the backend:

```powershell
cd D:\thesis\webapp\backend
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For top-level scripts:

```powershell
cd D:\thesis
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If your environment is already installed, you can skip reinstalling dependencies.

## 5. Index RAG Data into Qdrant

Run this after Qdrant is started:

```powershell
cd D:\thesis
.\.venv\Scripts\python.exe scripts\index_qdrant.py `
  --input data\processed\rag_chunks_final_for_rag.jsonl `
  --collection maternity_rag_chunks `
  --device cpu `
  --recreate
```

`--recreate` deletes the old Qdrant collection and creates a fresh one before indexing.

The expected final corpus size is:

```text
2,077 chunks
```

## 6. Test Qdrant Retrieval

Dense retrieval:

```powershell
cd D:\thesis
.\.venv\Scripts\python.exe scripts\query_qdrant.py `
  --query "dáº¥u hiá»‡u mang thai lÃ  gÃ¬" `
  --top-k 5
```

Hybrid retrieval with BM25 and reranker:

```powershell
cd D:\thesis
.\.venv\Scripts\python.exe scripts\query_qdrant.py `
  --query "trá»… kinh 5 ngÃ y cÃ³ thá»ƒ mang thai khÃ´ng" `
  --top-k 5 `
  --hybrid `
  --rerank `
  --chunks-file data\processed\rag_chunks_final_for_rag.jsonl
```

## 7. Start llama-server with Vulkan

Run this in a new PowerShell terminal:

```powershell
cd D:\thesis
D:\llama.cpp-vulkan\llama-server.exe `
  -m D:\thesis\models\Qwen2.5-7B-Instruct.Q4_K_M.gguf `
  --host 127.0.0.1 `
  --port 8080 `
  -c 4096 `
  -ngl 999
```

If the server starts successfully, it should expose:

```text
http://127.0.0.1:8080/v1/chat/completions
```

Quick terminal test:

```powershell
$body = @{
  messages = @(
    @{ role = "system"; content = "Báº¡n lÃ  trá»£ lÃ½ thai sáº£n tiáº¿ng Viá»‡t. Tráº£ lá»i rÃµ rÃ ng, khÃ´ng cháº©n Ä‘oÃ¡n cháº¯c cháº¯n, khÃ´ng thay tháº¿ bÃ¡c sÄ©." },
    @{ role = "user"; content = "Em bá»‹ trá»… kinh 5 ngÃ y thÃ¬ cÃ³ thá»ƒ mang thai khÃ´ng?" }
  )
  max_tokens = 220
  temperature = 0.05
  top_p = 0.8
} | ConvertTo-Json -Depth 5

$res = Invoke-RestMethod `
  -Uri "http://127.0.0.1:8080/v1/chat/completions" `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body $body

$res.choices[0].message.content
```

## 8. Configure Backend

Backend configuration file:

```text
D:\thesis\webapp\backend\.env
```

Important settings:

```env
MOCK_LLM=false
LLAMA_SERVER_URL=http://127.0.0.1:8080/v1/chat/completions

QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=maternity_rag_chunks

RAG_CHUNKS_FILE=data/processed/rag_chunks_final_for_rag.jsonl
RAG_USE_HYBRID=true
RAG_USE_RERANK=true

EMBEDDING_MODEL=BAAI/bge-m3
RAG_RERANKER_MODEL=BAAI/bge-reranker-v2-m3
```

Use `MOCK_LLM=true` only if you want to test the UI without llama-server.

## 9. Start Backend

Run this in another terminal:

```powershell
cd D:\thesis\webapp\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Use `python -m uvicorn` instead of calling `uvicorn.exe` directly because Windows application-control policy may block the executable.

Backend health check:

```text
http://127.0.0.1:8000/health
```

API docs:

```text
http://127.0.0.1:8000/docs
```

## 10. Start Frontend

Run this in another terminal:

```powershell
cd D:\thesis\webapp\frontend
npm install
npm run dev
```

Open:

```text
http://127.0.0.1:5173
```

Demo login:

```text
Email: demo@local
Password: demo123
```

## 11. Normal Running Order

Use this order when starting the full project:

1. Start Docker Desktop.
2. Start Qdrant:

```powershell
cd D:\thesis
docker compose up -d
```

3. Start llama-server:

```powershell
D:\llama.cpp-vulkan\llama-server.exe -m D:\thesis\models\Qwen2.5-7B-Instruct.Q4_K_M.gguf --host 127.0.0.1 --port 8080 -c 4096 -ngl 999
```

4. Start backend:

```powershell
cd D:\thesis\webapp\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

5. Start frontend:

```powershell
cd D:\thesis\webapp\frontend
npm run dev
```

6. Open:

```text
http://127.0.0.1:5173
```

## 12. Clear Chat History

The backend stores chat history in SQLite:

```text
D:\thesis\webapp\backend\storage\chat.db
```

To reset all demo chats, stop the backend and delete:

```powershell
Remove-Item D:\thesis\webapp\backend\storage\chat.db
```

Then restart the backend. It will recreate the database.

## 13. Evaluation Files

Final model-quality notebook:

```text
scripts/mebaucare_model_quality_eval_kaggle.ipynb
```

Final evaluation used:

- 125 validation samples;
- base Qwen2.5 7B model;
- LoRA-adapted model;
- ROUGE, BLEU, token overlap, latency, and win/loss metrics.

Important results:

```text
ROUGE-1 F1: base 0.457936 -> LoRA 0.638498
ROUGE-2 F1: base 0.213977 -> LoRA 0.301186
ROUGE-L F1: base 0.272607 -> LoRA 0.380482
BLEU:       base 3.531274 -> LoRA 9.138915
Win/loss:  LoRA wins 110/125 samples by ROUGE-1 F1
```

## 14. Common Problems

### uvicorn.exe is blocked

Use:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Qdrant connection fails

Check Docker:

```powershell
docker ps
```

Restart Qdrant:

```powershell
cd D:\thesis
docker compose down
docker compose up -d
```

### RAG returns weak evidence

Re-index the final corpus:

```powershell
cd D:\thesis
.\.venv\Scripts\python.exe scripts\index_qdrant.py --input data\processed\rag_chunks_final_for_rag.jsonl --collection maternity_rag_chunks --device cpu --recreate
```

### llama-server is not answering

Check that port `8080` is open and the server is still running:

```text
http://127.0.0.1:8080
```

Restart llama-server with the command in Section 7.

## 15. Notes

- Keep the GGUF model in `models/`.
- Keep the final RAG corpus in `data/processed/`.
- Keep the SFT train/validation data in `data/sft/`.
- Use the root README for running the full thesis project.
- Use `docs/THESIS_DOCUMENT.md` for project explanation.
- Use `docs/PROGRESS_REPORT_3_MONTHS.md` for the three-month progress report.

