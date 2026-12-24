from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # GROQ
    GROQ_API_KEY: str
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    # Backup: answers when the main model is out of daily requests, busy or down. GROQ counts
    # limits per model, so it has its own allowance. Empty = no backup.
    GROQ_BACKUP_MODEL: str = "openai/gpt-oss-20b"
    # Last resort at ANOTHER provider, for when GROQ itself is down or both GROQ models are out
    # of requests. Any OpenAI-compatible service works (Cerebras, OpenRouter, Together, ...).
    # Empty key = off.
    OTHER_PROVIDER_URL: str = "https://api.cerebras.ai/v1"
    OTHER_PROVIDER_KEY: str = ""
    OTHER_PROVIDER_MODEL: str = "gpt-oss-120b"

    # Redis & Database
    REDIS_URL: str = "redis://localhost:6379"
    DATABASE_URL: str = "sqlite:///./data/db/documind.db"

    # Models (fastembed / ONNX model names)
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    RERANKER_MODEL: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Tables & figures: an image-reading model describes charts and diagrams at upload.
    # Empty VISION_MODEL = no AI for figures (their text is read with OCR instead).
    VISION_MODEL: str = "qwen/qwen3.8-27b"
    MAX_VISION_FIGURES: int = 30     # image-model calls per document at most (largest figures first)
    AUTO_IMPROVE_CHARTS: bool = True # every night, describe weak charts properly (no clicking needed)
    ANSWER_CACHE: bool = True        # the same question about the same documents: saved answer, instantly
    ANSWER_CACHE_DAYS: float = 7     # how long a saved answer is kept
    MAX_FIGURES: int = 80            # figures kept per document (the rest of them: OCR text only)

    # Internal quality checks (app/evaluation), never shown to users.
    # RAGAS uses a separate, smaller "judge" model: Groq counts limits per model, so judging
    # does not use up the main model's daily requests (the answers being judged still do).
    RAGAS_JUDGE_MODEL: str = "openai/gpt-oss-20b"
    RAGAS_QUESTIONS: int = 5         # questions per RAGAS run (~4 main + ~10 judge requests each)
    AUTO_QUALITY_CHECKS: bool = True # nightly free search check, weekly RAGAS, search check after uploads

    # Chunking
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64

    # Retrieval
    MAX_CHUNKS_RETRIEVED: int = 20

    # Paths
    UPLOAD_DIR: str = "data/uploads"
    INDEX_DIR: str = "data/indexes"
    DB_DIR: str = "data/db"

    # OCR (optional — only needed for scanned/image-based PDFs)
    TESSERACT_CMD: str = ""

    class Config:
        env_file = ".env"


settings = Settings()
