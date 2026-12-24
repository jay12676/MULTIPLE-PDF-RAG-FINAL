import os
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, declarative_base
from app.config import settings

# Make sure the DB directory exists before creating the engine
os.makedirs(settings.DB_DIR, exist_ok=True)

engine = create_engine(
    settings.DATABASE_URL,
    # Required for SQLite when used across threads (Celery workers)
    connect_args={"check_same_thread": False},
    # Keep connections alive — avoids reconnect overhead
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    """FastAPI dependency — yields a DB session, closes it after request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Columns added after the first release. create_all() only creates MISSING TABLES, so a
# database made by an older version needs these added by hand (existing rows get NULL).
_ADDED_COLUMNS = {
    "documents": [("content_hash", "VARCHAR"), ("visuals", "VARCHAR"), ("headings", "VARCHAR"),
                  ("visuals_started", "DATETIME"),
                  ("page_numbers", "TEXT")],
    "chunks":    [("bbox", "VARCHAR")],
}
_ADDED_INDEXES = [
    ("ix_documents_content_hash", "documents", "content_hash"),
]


def add_missing_columns(bind=None):
    """Bring an older database up to date. Safe to run every start (does nothing when current)."""
    bind = bind or engine
    insp = inspect(bind)
    with bind.begin() as conn:
        for table, columns in _ADDED_COLUMNS.items():
            if not insp.has_table(table):
                continue
            have = {c["name"] for c in insp.get_columns(table)}
            for name, ddl in columns:
                if name not in have:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))
        for index, table, column in _ADDED_INDEXES:
            if insp.has_table(table):
                conn.execute(text(f"CREATE INDEX IF NOT EXISTS {index} ON {table} ({column})"))


def create_tables():
    """Call once at app startup to create all tables if they don't exist."""
    from app.storage import models  # noqa: F401 — import triggers model registration
    Base.metadata.create_all(bind=engine)
    add_missing_columns()
