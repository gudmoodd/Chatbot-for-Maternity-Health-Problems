from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Demo login
    DEMO_EMAIL: str = "demo@local"
    DEMO_PASSWORD: str = "demo123"
    DEMO_NAME: str = "Mẹ Bầu Demo"
    
    

    # CORS
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Database
    SQLITE_PATH: str = "./storage/chat.db"

    # LLM
    LLAMA_SERVER_URL: str = "http://127.0.0.1:8080/v1/chat/completions"
    BASE_MODEL_PATH: str = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
    ADAPTER_PATH: str = "D:\\thesis\\models\\qwen_vi_qa_qlora_adapter"
    LOAD_IN_4BIT: bool = False
    MOCK_LLM: bool = False

    MAX_NEW_TOKENS: int = 420
    TEMPERATURE: float = 0.05
    TOP_P: float = 0.8
    REPETITION_PENALTY: float = 1.05
    MAX_HISTORY_MESSAGES: int = 6

    # Qdrant RAG
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""
    QDRANT_COLLECTION: str = "maternity_rag_chunks"
    RAG_CHUNKS_FILE: str = "data/processed/rag_chunks_final_for_rag.jsonl"

    # Documents for ingest
    DOCS_DIR: str = "./data/docs"

    # Embedding
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    EMBEDDING_DEVICE: str = "cpu"
    RAG_RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"

    RAG_TOP_K: int = 4
    RAG_MIN_SCORE: float = 0.25
    RAG_USE_HYBRID: bool = False
    RAG_USE_RERANK: bool = False
    RAG_DENSE_CANDIDATES: int = 30
    RAG_BM25_CANDIDATES: int = 50
    RAG_RERANK_CANDIDATES: int = 12
    RAG_HYBRID_ALPHA: float = 0.5
    RAG_MAX_PER_DOC: int = 2
    RAG_DEBUG_SCORES: bool = True


    # Hybrid guard pipeline
    ENABLE_GUARD: bool = True
    GUARD_USE_BGE: bool = True
    GUARD_USE_LLM: bool = True
    GUARD_ONLY_RISKY: bool = True
    GUARD_DEBUG: bool = False

    # If GUARD_LLM_URL is empty, the app reuses LLAMA_SERVER_URL.
    # Leave GUARD_MODEL empty for llama.cpp servers that do not require model name.
    GUARD_LLM_URL: str = ""
    GUARD_MODEL: str = ""
    GUARD_MAX_TOKENS: int = 500
    GUARD_TIMEOUT_SECONDS: int = 120
    GUARD_RAG_CONTEXT_TOP_N: int = 3
    GUARD_RAG_CONTEXT_MAX_CHARS_PER_CHUNK: int = 700

    # BGE grounding checker
    BGE_GROUNDING_MODEL: str = "BAAI/bge-reranker-v2-m3"
    BGE_GROUNDING_DEVICE: str = "cpu"
    BGE_GROUNDING_TOP_N: int = 3
    BGE_GROUNDING_MAX_CHUNK_CHARS: int = 900
    BGE_GROUNDING_MAX_CLAIMS: int = 6
    BGE_GROUNDING_USE_SIGMOID: bool = True
    BGE_GROUNDING_MIN_ANSWER_SCORE: float = 0.55
    BGE_GROUNDING_MIN_CLAIM_SCORE: float = 0.50
    BGE_GROUNDING_MIN_CLAIM_RATIO: float = 0.50

    # Qdrant payload keys
    PAYLOAD_TEXT_KEY: str = "text"
    PAYLOAD_SOURCE_KEY: str = "source"
    PAYLOAD_CHUNK_ID_KEY: str = "chunk_id"

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache
def get_settings() -> Settings:
    return Settings()
