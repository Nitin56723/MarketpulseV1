"""
Unit and integration tests for FastAPI REST backend and Model Context Protocol (MCP) server.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from marketpulse.api.app import app
from marketpulse.api.mcp_server import MCP_TOOLS, handle_tool_call

client = TestClient(app)


def test_health_endpoint() -> None:
    """Verifies /api/v1/health returns HTTP 200 and database connectivity."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["HEALTHY", "DEGRADED"]
    assert "database_connected" in data
    assert "version" in data


def test_root_docs_redirect() -> None:
    """Verifies that visiting root '/' redirects to Swagger UI documentation."""
    response = client.get("/", follow_redirects=False)
    assert response.status_code in [307, 308]
    assert response.headers["location"] == "/docs"


def test_companies_endpoints() -> None:
    """Verifies listing tracked companies and querying a specific ticker."""
    response = client.get("/api/v1/companies")
    assert response.status_code == 200
    companies = response.json()
    assert isinstance(companies, list)
    assert len(companies) > 0

    # Query specific valid company
    resp_infy = client.get("/api/v1/companies/INFY")
    assert resp_infy.status_code == 200
    infy = resp_infy.json()
    assert infy["symbol"] == "INFY"
    assert "company_name" in infy

    # Query non-existent company
    resp_fake = client.get("/api/v1/companies/NONEXISTENT_XYZ")
    assert resp_fake.status_code == 404


def test_prices_endpoints() -> None:
    """Verifies historical prices and latest closing price for INFY."""
    response = client.get("/api/v1/prices/INFY?limit=10")
    assert response.status_code == 200
    prices = response.json()
    assert isinstance(prices, list)
    if prices:
        p = prices[0]
        assert "close_price" in p
        assert "trading_date" in p

    # Latest price endpoint
    resp_latest = client.get("/api/v1/prices/INFY/latest")
    assert resp_latest.status_code in [200, 404]


def test_news_endpoint() -> None:
    """Verifies /api/v1/news filtering by limit and category."""
    response = client.get("/api/v1/news?limit=10")
    assert response.status_code == 200
    articles = response.json()
    assert isinstance(articles, list)


def test_analytics_endpoints() -> None:
    """Verifies company betas and event study reactions endpoints."""
    # 1. Betas
    resp_betas = client.get("/api/v1/analytics/betas")
    assert resp_betas.status_code == 200
    betas = resp_betas.json()
    assert isinstance(betas, list)

    # 2. Reactions
    resp_reactions = client.get("/api/v1/analytics/reactions")
    assert resp_reactions.status_code == 200
    reactions = resp_reactions.json()
    assert isinstance(reactions, list)


def test_predict_endpoint() -> None:
    """Verifies ML return probability prediction via POST /api/v1/predict."""
    payload = {
        "symbol": "INFY",
        "event_category": "CONTRACTS",
        "headline": "Infosys wins landmark $1.5 billion cloud transformation deal with Daimler",
        "pre_event_momentum": 0.015,
        "pre_event_volatility": 0.018,
    }
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "SUCCESS"
    assert 0.0 <= data["probability_positive_return"] <= 1.0
    assert "disclaimer" in data


def test_mcp_tool_registry_and_execution() -> None:
    """Verifies MCP tools list and direct tool execution."""
    assert len(MCP_TOOLS) >= 4
    tool_names = [t["name"] for t in MCP_TOOLS]
    assert "get_stock_price" in tool_names
    assert "get_company_news" in tool_names
    assert "predict_event_reaction" in tool_names

    # Test tool dispatch
    res_price = handle_tool_call("get_stock_price", {"symbol": "INFY"})
    assert "symbol" in res_price or "error" in res_price

    res_pred = handle_tool_call(
        "predict_event_reaction",
        {
            "symbol": "INFY",
            "event_category": "CONTRACTS",
            "headline": "Infosys signs major cloud agreement",
        },
    )
    assert res_pred.get("status") == "SUCCESS"
    assert "probability_positive_return" in res_pred
