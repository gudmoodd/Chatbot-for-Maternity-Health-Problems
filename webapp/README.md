# Web Application

This folder contains the local web application for the Vietnamese maternity RAG chatbot.

## Components

- `backend/`: FastAPI backend, SQLite chat history, RAG retrieval, guard logic, and llama-server client.
- `frontend/`: React/Vite chat interface.

The full project setup is documented in the root [README.md](../README.md).

## Backend

```powershell
cd D:\thesis\webapp\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The backend expects:

- Qdrant running at `http://localhost:6333`
- llama-server running at `http://127.0.0.1:8080/v1/chat/completions`
- the final RAG corpus available at `data/processed/rag_chunks_final_for_rag.jsonl`

## Frontend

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
