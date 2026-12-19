import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from database.models import Base
from database.repository import Repository


@pytest.fixture(scope="session")
def pg_url(tmp_path_factory):
    """A real, throwaway PostgreSQL (embedded, unix socket) - skipped if pixeltable-pgserver is missing."""
    pgserver = pytest.importorskip("pixeltable_pgserver")
    srv = pgserver.get_server(tmp_path_factory.mktemp("pg"), cleanup_mode="stop")
    yield srv.get_uri().replace("postgresql://", "postgresql+asyncpg://", 1)
    srv.cleanup()


@pytest_asyncio.fixture(loop_scope="module")
async def repo(pg_url):
    engine = create_async_engine(pg_url, poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield Repository(async_sessionmaker(engine, expire_on_commit=False))
    await engine.dispose()
