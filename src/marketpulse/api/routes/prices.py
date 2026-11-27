"""
Historical and daily stock price endpoints.
"""

from __future__ import annotations

from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import desc, select

from marketpulse.api.schemas import StockPriceResponse
from marketpulse.warehouse.database import get_database_manager
from marketpulse.warehouse.schema import DimCompany, DimDate, FactStockPrices

router = APIRouter(prefix="/prices", tags=["Market Prices"])


@router.get("/{symbol}", response_model=List[StockPriceResponse])
def get_historical_prices(
    symbol: str,
    limit: int = Query(default=100, ge=1, le=1000),
    start_date: Optional[str] = None,
) -> List[StockPriceResponse]:
    """Retrieves chronological daily OHLCV prices for a specific stock ticker."""
    db = get_database_manager()
    with db.get_session() as session:
        # Verify company exists
        comp = session.execute(
            select(DimCompany).where(DimCompany.symbol == symbol.upper())
        ).scalar_one_or_none()

        if not comp:
            raise HTTPException(status_code=404, detail=f"Stock ticker '{symbol.upper()}' not found.")

        query = (
            select(FactStockPrices, DimDate.full_date)
            .join(DimDate, FactStockPrices.date_key == DimDate.date_key)
            .where(FactStockPrices.company_key == comp.company_key)
        )

        if start_date:
            query = query.where(DimDate.full_date >= start_date)

        query = query.order_by(desc(DimDate.full_date)).limit(limit)
        rows = session.execute(query).all()

        return [
            StockPriceResponse(
                symbol=comp.symbol,
                trading_date=str(full_date),
                open_price=p.open_price,
                high_price=p.high_price,
                low_price=p.low_price,
                close_price=p.close_price,
                adjusted_close=p.adjusted_close,
                volume=p.volume,
                is_synthetic=p.is_synthetic,
            )
            for p, full_date in reversed(rows)
        ]


@router.get("/{symbol}/latest", response_model=StockPriceResponse)
def get_latest_price(symbol: str) -> StockPriceResponse:
    """Retrieves the most recent closing price record for a ticker."""
    history = get_historical_prices(symbol=symbol, limit=1)
    if not history:
        raise HTTPException(status_code=404, detail=f"No price records found for ticker '{symbol.upper()}'.")
    return history[-1]
