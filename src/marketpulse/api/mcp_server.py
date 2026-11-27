"""
Model Context Protocol (MCP) server for MarketPulse.
Exposes financial data, event studies, and ML inference tools to AI clients via JSON-RPC stdio.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Dict, List, Optional
from sqlalchemy import desc, select

from marketpulse.analytics.service import AnalyticsService
from marketpulse.config import settings
from marketpulse.ml.predictor import ReturnPredictor
from marketpulse.warehouse.database import get_database_manager
from marketpulse.warehouse.schema import DimCompany, DimDate, FactNewsArticles, FactStockPrices

logger = logging.getLogger("marketpulse.mcp")


# =============================================================================
# TOOL IMPLEMENTATIONS
# =============================================================================

def get_stock_price(symbol: str) -> Dict[str, Any]:
    """Retrieves latest closing price and trading metrics for a stock ticker."""
    db = get_database_manager()
    with db.get_session() as session:
        comp = session.execute(
            select(DimCompany).where(DimCompany.symbol == symbol.upper())
        ).scalar_one_or_none()

        if not comp:
            return {"error": f"Symbol '{symbol.upper()}' is not tracked by MarketPulse."}

        row = session.execute(
            select(FactStockPrices, DimDate.full_date)
            .join(DimDate, FactStockPrices.date_key == DimDate.date_key)
            .where(FactStockPrices.company_key == comp.company_key)
            .order_by(desc(DimDate.full_date))
            .limit(1)
        ).first()

        if not row:
            return {"error": f"No price records found for '{symbol.upper()}'."}

        price, date_str = row
        return {
            "symbol": comp.symbol,
            "company_name": comp.company_name,
            "trading_date": str(date_str),
            "close_price": price.close_price,
            "open_price": price.open_price,
            "high_price": price.high_price,
            "low_price": price.low_price,
            "volume": price.volume,
            "is_synthetic": price.is_synthetic,
        }


def get_company_news(symbol: str, limit: int = 5) -> Dict[str, Any]:
    """Retrieves recent financial news articles and event classifications for a company."""
    db = get_database_manager()
    with db.get_session() as session:
        comp = session.execute(
            select(DimCompany).where(DimCompany.symbol == symbol.upper())
        ).scalar_one_or_none()

        if not comp:
            return {"error": f"Symbol '{symbol.upper()}' not found."}

        articles = session.execute(
            select(FactNewsArticles)
            .where(FactNewsArticles.company_key == comp.company_key)
            .order_by(desc(FactNewsArticles.published_at))
            .limit(limit)
        ).scalars().all()

        return {
            "symbol": comp.symbol,
            "article_count": len(articles),
            "articles": [
                {
                    "title": a.title,
                    "event_category": a.event_category,
                    "published_at": str(a.published_at),
                    "article_url": a.article_url,
                }
                for a in articles
            ],
        }


def get_event_impact(symbol: str) -> Dict[str, Any]:
    """Retrieves historical corporate events and abnormal stock returns (AR/CAR)."""
    service = AnalyticsService(settings=settings)
    df = service.get_event_reactions_dataframe()

    if df.empty:
        return {"symbol": symbol.upper(), "events": []}

    comp_df = df[df["symbol"] == symbol.upper()]
    return {
        "symbol": symbol.upper(),
        "event_count": len(comp_df),
        "events": comp_df.to_dict(orient="records"),
    }


def predict_event_reaction(
    symbol: str,
    event_category: str,
    headline: str,
) -> Dict[str, Any]:
    """Estimates probability of positive abnormal return following a corporate announcement."""
    predictor = ReturnPredictor(settings=settings)
    return predictor.predict_probability(
        symbol=symbol,
        event_category=event_category,
        headline=headline,
    )


# =============================================================================
# MCP PROTOCOL SCHEMAS & TOOL REGISTRY
# =============================================================================

MCP_TOOLS = [
    {
        "name": "get_stock_price",
        "description": "Get latest stock price, OHLCV, and volume for an Indian IT company.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "NSE Symbol (e.g. INFY, TCS, WIPRO, HCLTECH, TECHM, LTIM, PERSISTENT)",
                }
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "get_company_news",
        "description": "Get latest financial news articles and event classifications for a company.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "NSE Symbol (e.g. INFY, TCS)"},
                "limit": {"type": "integer", "description": "Number of articles to retrieve (default: 5)"},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "get_event_impact",
        "description": "Get historical corporate announcements and abnormal returns (AR, CAR).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "NSE Symbol (e.g. INFY, WIPRO)"}
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "predict_event_reaction",
        "description": "Use machine learning to estimate the probability of positive stock reaction for a headline.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "NSE Symbol (e.g. INFY)"},
                "event_category": {
                    "type": "string",
                    "description": "Category (CONTRACTS, EARNINGS, M_AND_A, MANAGEMENT, DIVIDENDS)",
                },
                "headline": {"type": "string", "description": "Corporate announcement headline text"},
            },
            "required": ["symbol", "event_category", "headline"],
        },
    },
]


def handle_tool_call(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatches tool execution based on JSON-RPC method request."""
    if tool_name == "get_stock_price":
        return get_stock_price(arguments.get("symbol", ""))
    elif tool_name == "get_company_news":
        return get_company_news(arguments.get("symbol", ""), arguments.get("limit", 5))
    elif tool_name == "get_event_impact":
        return get_event_impact(arguments.get("symbol", ""))
    elif tool_name == "predict_event_reaction":
        return predict_event_reaction(
            symbol=arguments.get("symbol", ""),
            event_category=arguments.get("event_category", "GENERAL"),
            headline=arguments.get("headline", ""),
        )
    else:
        return {"error": f"Unknown tool: {tool_name}"}


def run_mcp_server() -> None:
    """Runs a standard JSON-RPC loop over standard input / output for AI tool use."""
    sys.stderr.write("MarketPulse MCP Server started. Listening on stdio...\n")
    sys.stderr.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            req_id = req.get("id")
            method = req.get("method")
            params = req.get("params", {})

            if method == "tools/list":
                resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
            elif method == "tools/call":
                t_name = params.get("name")
                t_args = params.get("arguments", {})
                res = handle_tool_call(t_name, t_args)
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(res, indent=2)}]},
                }
            else:
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method '{method}' not found"},
                }

            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()

        except Exception as e:
            err_resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}}
            sys.stdout.write(json.dumps(err_resp) + "\n")
            sys.stdout.flush()
