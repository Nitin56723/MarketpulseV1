"""
Tracked company reference data and asset endpoints.
"""

from __future__ import annotations

from typing import List
from fastapi import APIRouter, HTTPException
from sqlalchemy import select

from marketpulse.api.schemas import CompanyResponse
from marketpulse.warehouse.database import get_database_manager
from marketpulse.warehouse.schema import DimCompany

router = APIRouter(prefix="/companies", tags=["Companies & Reference Data"])


@router.get("", response_model=List[CompanyResponse])
def list_companies() -> List[CompanyResponse]:
    """Retrieves all tracked Indian IT companies and benchmark index."""
    db = get_database_manager()
    with db.get_session() as session:
        companies = session.execute(
            select(DimCompany).order_by(DimCompany.symbol.asc())
        ).scalars().all()

        return [
            CompanyResponse(
                company_key=c.company_key,
                symbol=c.symbol,
                company_name=c.company_name,
                sector=c.sector,
                exchange=c.exchange,
                is_active=c.is_active,
            )
            for c in companies
        ]


@router.get("/{symbol}", response_model=CompanyResponse)
def get_company(symbol: str) -> CompanyResponse:
    """Retrieves profile and identifiers for a specific company symbol."""
    db = get_database_manager()
    with db.get_session() as session:
        c = session.execute(
            select(DimCompany).where(DimCompany.symbol == symbol.upper())
        ).scalar_one_or_none()

        if not c:
            raise HTTPException(status_code=404, detail=f"Company '{symbol.upper()}' not found.")

        return CompanyResponse(
            company_key=c.company_key,
            symbol=c.symbol,
            company_name=c.company_name,
            sector=c.sector,
            exchange=c.exchange,
            is_active=c.is_active,
        )
