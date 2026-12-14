from pathlib import Path
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings


def _ensure_sqlite_dir(url: str) -> None:
    if url.startswith("sqlite:///"):
        db_path = Path(url.replace("sqlite:///", "", 1))
        db_path.parent.mkdir(parents=True, exist_ok=True)


db_url = settings.resolved_database_url
connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
engine = create_engine(db_url, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    import app.models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    # Lightweight additive migration for existing SQLite databases
    insp = inspect(engine)
    if "analysis_results" in insp.get_table_names():
        cols = {c["name"] for c in insp.get_columns("analysis_results")}
        with engine.begin() as conn:
            if "lesions_json" not in cols:
                conn.execute(text("ALTER TABLE analysis_results ADD COLUMN lesions_json TEXT DEFAULT '[]'"))
            if "chronic_findings_json" not in cols:
                conn.execute(text("ALTER TABLE analysis_results ADD COLUMN chronic_findings_json TEXT DEFAULT '[]'"))
            if "fazekas_json" not in cols:
                conn.execute(text("ALTER TABLE analysis_results ADD COLUMN fazekas_json TEXT DEFAULT '{}'"))
