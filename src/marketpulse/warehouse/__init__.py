"""
PostgreSQL and Relational Data Warehouse module for MarketPulse.

Provides Star Schema definitions, database connection pooling,
idempotent dimension and fact loaders, and analytical SQL queries.
"""

from marketpulse.warehouse.database import DatabaseManager, get_database_manager
from marketpulse.warehouse.schema import (
    Base,
    DimCompany,
    DimDate,
    DimSource,
    FactStockPrices,
    FactNewsArticles,
    FactCompanyEvents,
    FactEventReactions,
    FactPipelineRuns,
    create_tables,
    drop_tables,
)
from marketpulse.warehouse.loaders import WarehouseLoader
from marketpulse.warehouse.queries import WarehouseQueries

__all__ = [
    "DatabaseManager",
    "get_database_manager",
    "Base",
    "DimCompany",
    "DimDate",
    "DimSource",
    "FactStockPrices",
    "FactNewsArticles",
    "FactCompanyEvents",
    "FactEventReactions",
    "FactPipelineRuns",
    "create_tables",
    "drop_tables",
    "WarehouseLoader",
    "WarehouseQueries",
]
