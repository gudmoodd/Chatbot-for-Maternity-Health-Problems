from datetime import datetime, timezone
from uuid import uuid4
import json

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from . import guard
from .auth import login_demo, require_user
from .db import connect, init_db, rows_to_dict
from .llm import llm
from .rag import rag
from .safety import analyze_question, refusal_answer, force_format
from .schema import LoginRequest, CreateSessionRequest, ChatRequest
from .settings import get_settings

settings = get_settings()

app = FastAPI(title="Qwen Maternity RAG Chatbot")

origins = [x.strip() for x in settings.CORS_ORIGINS.split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


@app.on_event("startup")
def startup():
    init_db()
    try:
        rag.load()
    except Exception as e:
        print(f"[WARN] RAG load failed: {e}")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mock_llm": settings.MOCK_LLM,
        "llm_loaded": llm.loaded,
    }


@app.post("/auth/login")
def login(payload: LoginRequest):
    return login_demo(payload.email, payload.password)


@app.get("/sessions")
def list_sessions(user=Depends(require_user)):
    conn = connect()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM chat_sessions
            WHERE user_email=?
            ORDER BY updated_at DESC
            """,
            (user["email"],),
        )
        sessions = rows_to_dict(cur.fetchall())
        return {"sessions": sessions}
    finally:
        conn.close()


@app.post("/sessions")
def create_session(payload: CreateSessionRequest, user=Depends(require_user)):
    session_id = str(uuid4())
    ts = now()
    title = payload.title.strip() or "Cuộc trò chuyện mới"

    conn = connect()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO chat_sessions(id, user_email, title, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, user["email"], title, ts, ts),
        )
        conn.commit()
        return {
            "id": session_id,
            "title": title,
            "created_at": ts,
            "updated_at": ts,
        }
    finally:
        conn.close()


@app.get("/sessions/{session_id}/messages")
def get_messages(session_id: str, user=Depends(require_user)):
    conn = connect()
    try:
        cur = conn.cursor()

        cur.execute(
            "SELECT id FROM chat_sessions WHERE id=? AND user_email=?",
            (session_id, user["email"]),
        )
        if not cur.fetchone():
            raise HTTPException(status_code=404, detail="Không tìm thấy session.")

        cur.execute(
            """
            SELECT id, session_id, role, content, metadata_json, created_at
            FROM chat_messages
            WHERE session_id=? AND user_email=?
            ORDER BY created_at ASC
            """,
            (session_id, user["email"]),
        )

        rows = rows_to_dict(cur.fetchall())

        for r in rows:
            try:
                r["metadata_json"] = json.loads(r.get("metadata_json") or "{}")
            except Exception:
                r["metadata_json"] = {}

        return {"messages": rows}
    finally:
        conn.close()


@app.post("/rag/reindex")
def reindex(user=Depends(require_user)):
    return rag.rebuild()


@app.post("/chat")
def chat(payload: ChatRequest, user=Depends(require_user)):
    """
    SQLite-safe chat endpoint.

    Điểm sửa:
    - Không giữ SQLite connection khi chạy RAG/LLM.
    - Nếu Qdrant/RAG lỗi, API không crash 500.
    - Lưu rag_error vào metadata để debug.
    """

    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Tin nhắn trống.")

    session_id = payload.session_id
    user_email = user["email"]

    user_message_id = str(uuid4())
    ts_user = now()

    # 1) Mở DB để validate session, lưu user message, lấy history ngắn.
    conn = connect()
    try:
        cur = conn.cursor()

        cur.execute(
            "SELECT id, title FROM chat_sessions WHERE id=? AND user_email=?",
            (session_id, user_email),
        )
        session = cur.fetchone()

        if not session:
            raise HTTPException(status_code=404, detail="Không tìm thấy session.")

        session_title = session["title"]

        cur.execute(
            """
            INSERT INTO chat_messages(id, session_id, user_email, role, content, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_message_id,
                session_id,
                user_email,
                "user",
                message,
                "{}",
                ts_user,
            ),
        )

        conn.commit()

        cur.execute(
            """
            SELECT role, content
            FROM chat_messages
            WHERE session_id=? AND user_email=? AND id != ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (session_id, user_email, user_message_id, settings.MAX_HISTORY_MESSAGES),
        )

        history = list(reversed([dict(r) for r in cur.fetchall()]))

    finally:
        conn.close()

    # 2) Chạy safety + RAG + LLM bên ngoài SQLite connection.
    safety = analyze_question(message)

    rag_error = None

    try:
        rag_results = rag.search(message)
    except Exception as e:
        rag_results = []
        rag_error = str(e)

    rag_context, sources_text = rag.format_context(rag_results)

    if rag_error:
        rag_context = (
            "Không truy xuất được RAG do lỗi hệ thống Qdrant. "
            "Hãy trả lời dựa trên kiến thức mô hình, nhưng phải cẩn trọng và "
            "khuyến nghị người dùng hỏi bác sĩ khi có dấu hiệu nguy hiểm."
        )
        sources_text = f"Không có nguồn RAG do lỗi: {rag_error}"

    guard_result = {
        "approved": True,
        "risk_level": "routine",
        "issues": [],
        "action": "pass",
        "safe_answer": "",
        "source": "not_run",
    }

    if safety["block"]:
        answer = refusal_answer()
        guard_result["source"] = "skipped_safety_block"
    else:
        raw_answer = llm.generate(
            user_message=message,
            rag_context=rag_context,
            safety_note=safety["safety_note"],
            sources_text=sources_text,
            history=history,
        )
        answer = force_format(
            raw_answer,
            sources_text,
            allow_urgent_warning=bool(safety["red_flags"]),
        )

        # 3-layer hybrid guard before returning to user:
        # output rule guard -> BGE grounding -> LLM guard only when risky/uncertain.
        guard_result = guard.check_answer(
            user_message=message,
            draft_answer=answer,
            rag_results=rag_results,
            safety_result=safety,
        )

        if not guard_result.get("approved"):
            safe_answer = (guard_result.get("safe_answer") or "").strip()
            if safe_answer:
                answer = force_format(
                    safe_answer,
                    sources_text,
                    allow_urgent_warning=True,
                )

    metadata = {
        "safety": safety,
        "rag_error": rag_error,
        "guard": guard_result,
        "rag_sources": [
            {
                "source": r["source"],
                "chunk_id": r["chunk_id"],
                "score": r["score"],
                "dense_score": r.get("dense_score"),
                "bm25_score": r.get("bm25_score"),
                "hybrid_score": r.get("hybrid_score"),
                "rerank_score": r.get("rerank_score"),
                "retrieval_mode": r.get("retrieval_mode"),
                "title": r.get("title"),
            }
            for r in rag_results
        ],
    }

    assistant_message_id = str(uuid4())
    ts_assistant = now()
    
    conn = connect()
    try:
        cur = conn.cursor()

        cur.execute(
            """
            INSERT INTO chat_messages(id, session_id, user_email, role, content, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                assistant_message_id,
                session_id,
                user_email,
                "assistant",
                answer,
                json.dumps(metadata, ensure_ascii=False),
                ts_assistant,
            ),
        )

        new_title = session_title

        if new_title == "Cuộc trò chuyện mới":
            new_title = message[:48] + ("..." if len(message) > 48 else "")

        cur.execute(
            """
            UPDATE chat_sessions
            SET title=?, updated_at=?
            WHERE id=? AND user_email=?
            """,
            (new_title, ts_assistant, session_id, user_email),
        )

        conn.commit()

    finally:
        conn.close()

    return {
        "user_message": {
            "id": user_message_id,
            "session_id": session_id,
            "role": "user",
            "content": message,
            "metadata_json": {},
            "created_at": ts_user,
        },
        "assistant_message": {
            "id": assistant_message_id,
            "session_id": session_id,
            "role": "assistant",
            "content": answer,
            "metadata_json": metadata,
            "created_at": ts_assistant,
        },
    }
