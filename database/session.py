import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

load_dotenv()   # so DATABASE_URL in .env is honoured whichever module is imported first

ROOT = Path(__file__).resolve().parent.parent
DEV_SOCKET_DIR = ROOT / "data" / "pgdata"                 # where scripts/dev_db.py runs its embedded Postgres
LOCALHOST_URL = "postgresql+asyncpg://postgres:postgres@localhost:5432/ars"


def default_url() -> str:
    """DATABASE_URL if set; else the embedded dev database if scripts/dev_db.py is running; else localhost."""
    if os.getenv("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    if (DEV_SOCKET_DIR / ".s.PGSQL.5432").exists():
        return f"postgresql+asyncpg://postgres:@/postgres?host={DEV_SOCKET_DIR}"
    return LOCALHOST_URL


DEFAULT_URL = default_url()


def make_engine(url: str | None = None) -> AsyncEngine:
    return create_async_engine(url or default_url(), pool_pre_ping=True)


engine = make_engine()
SessionLocal = async_sessionmaker(engine, expire_on_commit=False)
