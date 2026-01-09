"""
VisionBox AI Platform - Database Session Management

Provides database engine and session factories.
Supports SQLite (edge) and PostgreSQL/TimescaleDB (cloud).
"""

import os
from contextlib import contextmanager
from typing import Generator, Optional

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

# Environment variables for database configuration
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./visionbox.db")
DATABASE_ECHO = os.getenv("DATABASE_ECHO", "false").lower() == "true"


def get_engine(
    url: Optional[str] = None,
    echo: bool = False,
    **kwargs
) -> Engine:
    """
    Create database engine.
    
    Args:
        url: Database URL. Defaults to DATABASE_URL env var.
        echo: Enable SQL logging.
        **kwargs: Additional engine arguments.
    
    Returns:
        SQLAlchemy Engine instance.
    """
    db_url = url or DATABASE_URL
    
    # SQLite-specific configuration for edge deployment
    if db_url.startswith("sqlite"):
        # Use StaticPool for SQLite to handle multi-threading
        kwargs.setdefault("connect_args", {"check_same_thread": False})
        kwargs.setdefault("poolclass", StaticPool)
        
        engine = create_engine(db_url, echo=echo, **kwargs)
        
        # Enable WAL mode for better concurrency
        @event.listens_for(engine, "connect")
        def set_sqlite_pragma(dbapi_conn, connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA cache_size=-64000")  # 64MB cache
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
        
        return engine
    
    # PostgreSQL/TimescaleDB configuration
    else:
        kwargs.setdefault("pool_size", 10)
        kwargs.setdefault("max_overflow", 20)
        kwargs.setdefault("pool_pre_ping", True)
        
        return create_engine(db_url, echo=echo, **kwargs)


# Global engine and session factory
_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker] = None


def _get_engine() -> Engine:
    """Get or create the global engine."""
    global _engine
    if _engine is None:
        _engine = get_engine(echo=DATABASE_ECHO)
    return _engine


def _get_session_factory() -> sessionmaker:
    """Get or create the session factory."""
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=_get_engine()
        )
    return _SessionLocal


def get_session() -> Generator[Session, None, None]:
    """
    Get a database session.
    
    Usage:
        with get_session() as session:
            session.query(Pipeline).all()
    
    Or as a FastAPI dependency:
        def get_pipelines(db: Session = Depends(get_session)):
            return db.query(Pipeline).all()
    """
    session = _get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def DatabaseSession() -> Generator[Session, None, None]:
    """
    Context manager for database sessions.
    
    Usage:
        with DatabaseSession() as session:
            pipeline = session.query(Pipeline).first()
    """
    session = _get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# =============================================================================
# Async Support (Optional, for high-performance scenarios)
# =============================================================================

try:
    from sqlalchemy.ext.asyncio import (
        create_async_engine,
        AsyncSession,
        async_sessionmaker,
    )
    
    ASYNC_DATABASE_URL = os.getenv(
        "ASYNC_DATABASE_URL",
        DATABASE_URL.replace("sqlite://", "sqlite+aiosqlite://")
                    .replace("postgresql://", "postgresql+asyncpg://")
    )
    
    _async_engine = None
    _AsyncSessionLocal = None
    
    def _get_async_engine():
        global _async_engine
        if _async_engine is None:
            _async_engine = create_async_engine(
                ASYNC_DATABASE_URL,
                echo=DATABASE_ECHO,
            )
        return _async_engine
    
    def _get_async_session_factory():
        global _AsyncSessionLocal
        if _AsyncSessionLocal is None:
            _AsyncSessionLocal = async_sessionmaker(
                autocommit=False,
                autoflush=False,
                bind=_get_async_engine(),
                class_=AsyncSession,
            )
        return _AsyncSessionLocal
    
    async def get_async_session():
        """
        Get an async database session.
        
        Usage as FastAPI dependency:
            async def get_pipelines(db: AsyncSession = Depends(get_async_session)):
                result = await db.execute(select(Pipeline))
                return result.scalars().all()
        """
        async with _get_async_session_factory()() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

except ImportError:
    # Async dependencies not installed
    async def get_async_session():
        raise NotImplementedError(
            "Async database support requires aiosqlite or asyncpg. "
            "Install with: pip install aiosqlite asyncpg"
        )


# =============================================================================
# Database Initialization
# =============================================================================

def init_database(seed_data: bool = True):
    """
    Initialize database tables and optionally seed with default data.
    
    Args:
        seed_data: Whether to seed default models and industry configs.
    """
    from .models import Base, init_db, seed_models, seed_industry_configs
    
    engine = _get_engine()
    init_db(engine)
    
    if seed_data:
        with DatabaseSession() as session:
            seed_models(session)
            seed_industry_configs(session)


def reset_database():
    """Drop all tables and recreate. WARNING: Destroys all data."""
    from .models import Base
    
    engine = _get_engine()
    Base.metadata.drop_all(engine)
    init_database(seed_data=True)
