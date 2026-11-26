"""
Database connection management and engine configuration for MarketPulse.

Supports PostgreSQL with connection pooling and SQLite for local development.
"""

from contextlib import contextmanager
import logging
from typing import Generator, Optional
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, sessionmaker, Session

from marketpulse.config import settings

logger = logging.getLogger("marketpulse.warehouse.database")


class DatabaseManager:
    """Manages database engine, connection pooling, and transactional sessions."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        self.database_url = database_url or settings.database_url
        self.engine: Engine = self._create_engine()
        self.session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    def _create_engine(self) -> Engine:
        """Configures SQLAlchemy engine according to the active database dialect."""
        url = self.database_url
        if url.startswith("sqlite"):
            # SQLite parameters for thread safety in development/tests
            return create_engine(
                url,
                connect_args={"check_same_thread": False},
                echo=False,
            )
        else:
            # Production PostgreSQL with connection pooling & pre-ping healthcheck
            return create_engine(
                url,
                pool_size=10,
                max_overflow=20,
                pool_pre_ping=True,
                pool_recycle=3600,
                echo=False,
            )

    def check_connection(self) -> bool:
        """Verifies database reachability by executing a ping query."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as e:
            logger.warning(f"Database connection check failed for {self.database_url}: {e}")
            return False

    @contextmanager
    def get_session(self) -> Generator[Session, None, None]:
        """Provides a transactional database session context."""
        session: Session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


def get_database_manager(database_url: Optional[str] = None) -> DatabaseManager:
    """Factory function for DatabaseManager instance."""
    return DatabaseManager(database_url=database_url)
