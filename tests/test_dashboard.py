"""
Unit and integration tests for MarketPulse Streamlit Dashboard components and charts.
"""

import pandas as pd
import plotly.graph_objects as go
import pytest

from marketpulse.dashboard.charts import (
    plot_beta_sensitivity_bar,
    plot_candlestick_with_volume,
    plot_event_study_car_curve,
    plot_sentiment_breakdown,
)
from marketpulse.dashboard.data_service import (
    fetch_company_betas,
    fetch_company_summary,
    fetch_event_reactions,
    fetch_quality_report,
    fetch_recent_news,
    fetch_stock_history,
    fetch_warehouse_kpis,
    predict_event_probability,
)


class TestDashboardCharts:
    """Tests interactive Plotly visualization generators."""

    def test_plot_candlestick_with_volume_empty(self):
        fig = plot_candlestick_with_volume(pd.DataFrame(), "INFY")
        assert isinstance(fig, go.Figure)

    def test_plot_candlestick_with_volume_valid_data(self):
        df = pd.DataFrame(
            {
                "trading_date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
                "open_price": [1500.0, 1510.0, 1520.0, 1530.0],
                "high_price": [1520.0, 1530.0, 1540.0, 1550.0],
                "low_price": [1490.0, 1500.0, 1510.0, 1520.0],
                "close_price": [1510.0, 1525.0, 1515.0, 1545.0],
                "volume": [100000, 120000, 110000, 130000],
            }
        )
        fig = plot_candlestick_with_volume(df, "INFY")
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 2  # Candlestick + Volume (and MA)

    def test_plot_event_study_car_curve(self):
        fig = plot_event_study_car_curve(
            car_pre=-0.01,
            ar_0=0.035,
            car_post=0.02,
            headline="INFY wins mega cloud deal",
        )
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1
        assert "lines+markers+text" in fig.data[0].mode

    def test_plot_beta_sensitivity_bar(self):
        df = pd.DataFrame(
            [
                {"symbol": "INFY", "beta": 1.15},
                {"symbol": "TCS", "beta": 0.92},
            ]
        )
        fig = plot_beta_sensitivity_bar(df)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 1

    def test_plot_sentiment_breakdown(self):
        df = pd.DataFrame(
            [
                {"event_category": "EARNINGS"},
                {"event_category": "EARNINGS"},
                {"event_category": "DEAL_WIN"},
            ]
        )
        fig = plot_sentiment_breakdown(df)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 1


class TestDashboardDataService:
    """Tests the cached data retrieval service."""

    def test_fetch_warehouse_kpis(self):
        kpis = fetch_warehouse_kpis()
        assert isinstance(kpis, dict)
        assert "fact_stock_prices" in kpis
        assert "fact_news_articles" in kpis

    def test_fetch_company_summary(self):
        df = fetch_company_summary()
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert "symbol" in df.columns

    def test_fetch_stock_history(self):
        df = fetch_stock_history("INFY", limit=10)
        assert isinstance(df, pd.DataFrame)

    def test_fetch_recent_news(self):
        df = fetch_recent_news(limit=10)
        assert isinstance(df, pd.DataFrame)

    def test_fetch_company_betas(self):
        df = fetch_company_betas()
        assert isinstance(df, pd.DataFrame)

    def test_fetch_event_reactions(self):
        df = fetch_event_reactions()
        assert isinstance(df, pd.DataFrame)

    def test_fetch_quality_report(self):
        report = fetch_quality_report()
        assert isinstance(report, dict)
        assert "quality_score" in report
        assert "overall_status" in report

    def test_predict_event_probability(self):
        pred = predict_event_probability(
            symbol="INFY",
            event_category="CONTRACTS",
            headline="Infosys signs record cloud transformation contract",
        )
        assert isinstance(pred, dict)
        if pred.get("status") != "MODEL_UNAVAILABLE":
            assert "probability_positive_return" in pred
            assert "predicted_positive_reaction" in pred
