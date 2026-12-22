from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # GROQ
    GROQ_API_KEY: str
    GROQ_MODEL: str = "openai/gpt-oss-120b"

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
    MAX_FIGURES: int = 80            # figures kept per document (the rest of them: OCR text only)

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
