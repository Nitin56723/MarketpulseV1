"""
Financial news and corporate announcement endpoints.
"""

from __future__ import annotations

from typing import List, Optional
from fastapi import APIRouter, Query
from sqlalchemy import desc, select

from marketpulse.api.schemas import NewsArticleResponse
from marketpulse.warehouse.database import get_database_manager
from marketpulse.warehouse.schema import DimCompany, DimSource, FactNewsArticles

router = APIRouter(prefix="/news", tags=["Financial News"])


@router.get("", response_model=List[NewsArticleResponse])
def list_news(
    symbol: Optional[str] = None,
    category: Optional[str] = None,
    limit: int = Query(default=50, ge=1, le=500),
) -> List[NewsArticleResponse]:
    """Retrieves financial news articles with optional symbol and category filtering."""
    db = get_database_manager()
    with db.get_session() as session:
        query = (
            select(FactNewsArticles, DimSource.source_name)
            .join(DimSource, FactNewsArticles.source_key == DimSource.source_key)
        )

        if symbol:
            comp = session.execute(
                select(DimCompany).where(DimCompany.symbol == symbol.upper())
            ).scalar_one_or_none()
            if comp:
                query = query.where(FactNewsArticles.company_key == comp.company_key)

        if category:
            query = query.where(FactNewsArticles.event_category == category.upper())

        query = query.order_by(desc(FactNewsArticles.published_at)).limit(limit)
        rows = session.execute(query).all()

        return [
            NewsArticleResponse(
                article_key=a.article_key,
                title=a.title,
                article_url=a.article_url,
                source_name=source_name,
                event_category=a.event_category,
                published_at=str(a.published_at) if a.published_at else None,
                associated_companies=a.associated_companies,
            )
            for a, source_name in rows
        ]
