"""
Star Schema relational database definitions for the MarketPulse Data Warehouse.
"""

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


# =============================================================================
# DIMENSION TABLES
# =============================================================================

class DimCompany(Base):
    """Dimension table storing tracked company profiles and asset identifiers."""

    __tablename__ = "dim_company"

    company_key = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(20), unique=True, nullable=False, index=True)
    company_name = Column(String(100), nullable=False)
    sector = Column(String(50), nullable=False, default="Information Technology")
    exchange = Column(String(20), nullable=False, default="NSE")
    is_active = Column(Boolean, nullable=False, default=True)

    # Relationships
    stock_prices = relationship("FactStockPrices", back_populates="company")
    events = relationship("FactCompanyEvents", back_populates="company")


class DimDate(Base):
    """Calendar dimension table for temporal navigation, partitioning, and joins."""

    __tablename__ = "dim_date"

    date_key = Column(Integer, primary_key=True)  # Format: YYYYMMDD (e.g. 20261125)
    full_date = Column(String(10), unique=True, nullable=False, index=True)  # YYYY-MM-DD
    day_of_week = Column(Integer, nullable=False)  # 0 = Monday, 6 = Sunday
    day_name = Column(String(15), nullable=False)  # 'Monday'
    month = Column(Integer, nullable=False)  # 1 to 12
    month_name = Column(String(15), nullable=False)  # 'November'
    quarter = Column(Integer, nullable=False)  # 1 to 4
    year = Column(Integer, nullable=False, index=True)
    is_weekend = Column(Boolean, nullable=False, default=False)

    # Relationships
    stock_prices = relationship("FactStockPrices", back_populates="date_dim")


class DimSource(Base):
    """Dimension table tracking publishers, news feeds, and market APIs."""

    __tablename__ = "dim_source"

    source_key = Column(Integer, primary_key=True, autoincrement=True)
    source_name = Column(String(100), unique=True, nullable=False)
    source_type = Column(String(50), nullable=False, default="RSS_FEED")
    domain = Column(String(100), nullable=True)

    # Relationships
    news_articles = relationship("FactNewsArticles", back_populates="source")


# =============================================================================
# FACT TABLES
# =============================================================================

class FactStockPrices(Base):
    """Fact table containing daily OHLCV equity and benchmark records."""

    __tablename__ = "fact_stock_prices"

    price_key = Column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    company_key = Column(Integer, ForeignKey("dim_company.company_key"), nullable=False, index=True)
    date_key = Column(Integer, ForeignKey("dim_date.date_key"), nullable=False, index=True)
    open_price = Column(Float, nullable=False)
    high_price = Column(Float, nullable=False)
    low_price = Column(Float, nullable=False)
    close_price = Column(Float, nullable=False)
    adjusted_close = Column(Float, nullable=False)
    volume = Column(BigInteger, nullable=False, default=0)
    is_synthetic = Column(Boolean, nullable=False, default=False)
    collected_at = Column(DateTime, nullable=True)
    run_id = Column(String(50), nullable=True)

    # Relationships
    company = relationship("DimCompany", back_populates="stock_prices")
    date_dim = relationship("DimDate", back_populates="stock_prices")

    # Constraints and Compound Index for sub-millisecond retrieval & upsert
    __table_args__ = (
        UniqueConstraint("company_key", "date_key", name="uq_stock_company_date"),
        Index("ix_stock_company_date", "company_key", "date_key"),
    )


class FactNewsArticles(Base):
    """Fact table containing cleaned, deduplicated financial news articles."""

    __tablename__ = "fact_news_articles"

    article_key = Column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    company_key = Column(Integer, ForeignKey("dim_company.company_key"), nullable=True, index=True)
    source_key = Column(Integer, ForeignKey("dim_source.source_key"), nullable=False, index=True)
    published_date_key = Column(Integer, ForeignKey("dim_date.date_key"), nullable=True, index=True)
    published_at = Column(DateTime, nullable=False)
    collected_at = Column(DateTime, nullable=False)
    title = Column(String(500), nullable=False)
    description = Column(Text, nullable=True)
    article_url = Column(String(1000), nullable=False)
    content_hash = Column(String(64), unique=True, nullable=False, index=True)
    associated_companies = Column(String(100), nullable=True)
    event_category = Column(String(50), nullable=False, default="GENERAL", index=True)
    run_id = Column(String(50), nullable=True)

    # Relationships
    source = relationship("DimSource", back_populates="news_articles")
    events = relationship("FactCompanyEvents", back_populates="article")


class FactCompanyEvents(Base):
    """Fact table tracking material corporate actions derived from announcements."""

    __tablename__ = "fact_company_events"

    event_key = Column(Integer, primary_key=True, autoincrement=True)
    company_key = Column(Integer, ForeignKey("dim_company.company_key"), nullable=False, index=True)
    article_key = Column(BigInteger, ForeignKey("fact_news_articles.article_key"), nullable=True, index=True)
    event_date_key = Column(Integer, ForeignKey("dim_date.date_key"), nullable=False, index=True)
    event_category = Column(String(50), nullable=False, index=True)
    headline = Column(String(500), nullable=False)
    classification_method = Column(String(50), nullable=False, default="KEYWORD")

    # Relationships
    company = relationship("DimCompany", back_populates="events")
    article = relationship("FactNewsArticles", back_populates="events")
    reaction = relationship("FactEventReactions", uselist=False, back_populates="event")

    __table_args__ = (
        Index("ix_events_company_date", "company_key", "event_date_key"),
    )


class FactEventReactions(Base):
    """Fact table storing subsequent stock price returns surrounding corporate events."""

    __tablename__ = "fact_event_reactions"

    reaction_key = Column(Integer, primary_key=True, autoincrement=True)
    event_key = Column(Integer, ForeignKey("fact_company_events.event_key"), unique=True, nullable=False)
    company_key = Column(Integer, ForeignKey("dim_company.company_key"), nullable=False, index=True)
    event_date = Column(Date, nullable=False)
    return_1d = Column(Float, nullable=True)
    return_3d = Column(Float, nullable=True)
    return_5d = Column(Float, nullable=True)
    abnormal_return = Column(Float, nullable=True)
    cumulative_abnormal_return = Column(Float, nullable=True)

    # Relationships
    event = relationship("FactCompanyEvents", back_populates="reaction")


class FactPipelineRuns(Base):
    """Fact table storing pipeline audit executions, health, and throughput."""

    __tablename__ = "fact_pipeline_runs"

    run_id = Column(String(50), primary_key=True)
    pipeline_name = Column(String(100), nullable=False, index=True)
    started_at = Column(DateTime, nullable=False)
    completed_at = Column(DateTime, nullable=True)
    status = Column(String(20), nullable=False)  # SUCCESS, PARTIAL, FAILED
    records_processed = Column(Integer, nullable=False, default=0)
    error_message = Column(Text, nullable=True)


def create_tables(engine: Engine) -> None:
    """Creates all Star Schema tables if they do not exist."""
    Base.metadata.create_all(bind=engine)


def drop_tables(engine: Engine) -> None:
    """Drops all Star Schema tables (primarily used in test suite isolation)."""
    Base.metadata.drop_all(bind=engine)
