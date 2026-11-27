"""
FastAPI application factory for MarketPulse.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from marketpulse.api.routes import analytics, companies, health, news, predictions, prices
from marketpulse.config import settings


def create_app() -> FastAPI:
    """Instantiates and configures the FastAPI platform service."""
    app = FastAPI(
        title="MarketPulse API",
        description=(
            "Event-Driven Financial Data Platform for Indian IT Stocks. "
            "Provides endpoints for market data, financial news, quantitative "
            "event studies, and ML return probability estimation."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Cross-Origin Resource Sharing (CORS) Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register API v1 Routers
    api_prefix = "/api/v1"
    app.include_router(health.router, prefix=api_prefix)
    app.include_router(companies.router, prefix=api_prefix)
    app.include_router(prices.router, prefix=api_prefix)
    app.include_router(news.router, prefix=api_prefix)
    app.include_router(analytics.router, prefix=api_prefix)
    app.include_router(predictions.router, prefix=api_prefix)

    @app.get("/", include_in_schema=False)
    def root_redirect() -> RedirectResponse:
        """Redirects root URL to interactive Swagger API documentation."""
        return RedirectResponse(url="/docs")

    return app


app = create_app()
