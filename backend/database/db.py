from contextlib import asynccontextmanager
from typing import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import declarative_base

from core.config import get_settings

settings = get_settings()

Base = declarative_base()

engine: AsyncEngine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,
    pool_size=settings.DB_POOL_SIZE,
    max_overflow=settings.DB_MAX_OVERFLOW,
    pool_pre_ping=True,
)

SessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def init_database() -> None:
    """Initialize database connection."""
    # For SQLite, we don't need to create extensions
    if "postgresql" in settings.DATABASE_URL:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))


async def close_database() -> None:
    """Dispose engine connections."""
    await engine.dispose()


async def get_database_status() -> dict:
    """Return simple health information for the database."""
    async with engine.connect() as conn:
        result = await conn.execute(text("SELECT now()"))
        return {"status": "online", "timestamp": result.scalar()}


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that yields a database session."""
    session: AsyncSession = SessionLocal()
    try:
        yield session
    finally:
        await session.close()


__all__ = [
    "Base",
    "engine",
    "SessionLocal",
    "init_database",
    "close_database",
    "get_session",
    "get_database_status",
]

