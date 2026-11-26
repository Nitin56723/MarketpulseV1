"""
Unit tests for Financial Analytics and Event Studies (Module 7).
Tests OLS Alpha/Beta calibration, AR/CAR abnormal returns, p-value calculations, and warehouse persistence.
"""

from __future__ import annotations

import math
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from marketpulse.analytics.event_study import EventStudyEngine
from marketpulse.analytics.market_models import MarketModelEstimator
from marketpulse.analytics.models import EventStudyConfig, EventStudyResult
from marketpulse.analytics.persistence import EventReactionPersister
from marketpulse.analytics.service import AnalyticsService
from marketpulse.config import Settings
from marketpulse.warehouse.database import DatabaseManager
from marketpulse.warehouse.schema import (
    Base,
    DimCompany,
    DimDate,
    DimSource,
    FactCompanyEvents,
    FactEventReactions,
    FactStockPrices,
    create_tables,
)


def test_market_model_ols_deterministic() -> None:
    """Verifies that OLS regression recovers exact alpha, beta, and R^2."""
    estimator = MarketModelEstimator()

    # Synthetic benchmark returns
    rng = np.random.RandomState(42)
    bench_returns = rng.normal(0.0005, 0.015, 100)

    # Stock returns with true alpha=0.002, beta=1.35 and tiny noise
    true_alpha = 0.002
    true_beta = 1.35
    stock_returns = true_alpha + true_beta * bench_returns

    alpha, beta, r_squared, res_std = estimator.estimate_ols(stock_returns, bench_returns)

    assert pytest.approx(alpha, abs=1e-5) == true_alpha
    assert pytest.approx(beta, abs=1e-5) == true_beta
    assert pytest.approx(r_squared, abs=1e-4) == 1.0
    assert pytest.approx(res_std, abs=1e-5) == 0.0


def test_two_tailed_p_value_calculation() -> None:
    """Verifies p-value calculation via error function against standard normal critical values."""
    p_0 = EventStudyEngine.calculate_two_tailed_p_value(0.0)
    assert pytest.approx(p_0, abs=1e-3) == 1.0

    p_196 = EventStudyEngine.calculate_two_tailed_p_value(1.95996)
    assert pytest.approx(p_196, abs=1e-3) == 0.05

    p_258 = EventStudyEngine.calculate_two_tailed_p_value(2.57583)
    assert pytest.approx(p_258, abs=1e-3) == 0.01


def test_event_study_abnormal_returns_shock() -> None:
    """
    Tests that an intentional +5% return shock on event day T_0 produces
    a statistically significant positive abnormal return (AR) and CAR.
    """
    engine = EventStudyEngine(db_manager=None)  # type: ignore

    # Construct 35 trading days
    dates = pd.date_range("2026-01-01", periods=35, freq="B")
    bench_prices = [40000.0]
    stock_prices = [1800.0]

    for i in range(1, 35):
        bench_ret = 0.001
        bench_prices.append(bench_prices[-1] * (1 + bench_ret))

        # Stock tracks benchmark with beta=1.0, but on day 25 has a +5% surprise shock
        shock = 0.05 if i == 25 else 0.001
        stock_prices.append(stock_prices[-1] * (1 + shock))

    bench_df = pd.DataFrame({"trading_date": dates, "close_price": bench_prices})
    stock_df = pd.DataFrame({"trading_date": dates, "close_price": stock_prices})

    event_date_str = dates[25].strftime("%Y-%m-%d")

    res = engine.analyze_event(
        event_key=1,
        company_key=10,
        symbol="INFY",
        event_date_str=event_date_str,
        event_category="EARNINGS",
        headline="Infosys reports strong Q3 beat",
        stock_df=stock_df,
        bench_df=bench_df,
    )

    assert res.abnormal_return_t_0 is not None
    # Day 0 abnormal return should be close to 5% - 0.1% = ~4.9%
    assert res.abnormal_return_t_0 > 0.04
    assert res.car_full_window is not None
    assert res.car_full_window > 0.04
    assert res.is_statistically_significant is True


def test_event_reaction_persistence() -> None:
    """Verifies saving EventStudyResult into fact_event_reactions in SQLite data warehouse."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "test_analytics.db"
        test_db = DatabaseManager(database_url=f"sqlite:///{db_path}")
        create_tables(test_db.engine)

        with test_db.get_session() as session:
            # Seed company
            comp = DimCompany(company_key=1, symbol="INFY", company_name="Infosys Ltd")
            session.add(comp)

            # Seed event
            event = FactCompanyEvents(
                event_key=101,
                company_key=1,
                event_date_key=20260120,
                event_category="CONTRACTS",
                headline="Infosys wins major $1.5B cloud deal",
            )
            session.add(event)

        persister = EventReactionPersister(test_db)
        sample_result = EventStudyResult(
            event_key=101,
            company_key=1,
            symbol="INFY",
            event_date="2026-01-20",
            event_category="CONTRACTS",
            headline="Infosys wins major $1.5B cloud deal",
            alpha=0.0005,
            beta=1.12,
            return_t_0=0.035,
            return_t_plus_1=0.012,
            abnormal_return_t_0=0.028,
            car_pre_event=0.004,
            car_post_event=0.015,
            car_full_window=0.047,
            t_statistic=2.85,
            p_value=0.0044,
            is_statistically_significant=True,
        )

        persister.persist_results([sample_result])

        with test_db.get_session() as session:
            reactions = session.query(FactEventReactions).all()
            assert len(reactions) == 1
            r = reactions[0]
            assert r.event_key == 101
            assert r.company_key == 1
            assert pytest.approx(r.abnormal_return, abs=1e-4) == 0.028
            assert pytest.approx(r.cumulative_abnormal_return, abs=1e-4) == 0.047

        # Dispose connection pool to allow clean directory cleanup on Windows
        test_db.engine.dispose()


def test_analytics_service_flow() -> None:
    """Verifies end-to-end execution of AnalyticsService with company betas and event studies."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "test_service.db"
        test_db = DatabaseManager(database_url=f"sqlite:///{db_path}")
        create_tables(test_db.engine)

        try:
            with test_db.get_session() as session:
                # Add NIFTY IT and TCS
                c_bench = DimCompany(company_key=1, symbol="^CNXIT", company_name="NIFTY IT Index")
                c_tcs = DimCompany(company_key=2, symbol="TCS", company_name="Tata Consultancy Services")
                session.add_all([c_bench, c_tcs])

                # Seed 10 dates and prices
                for idx in range(1, 11):
                    d_key = 20260100 + idx
                    dt_str = f"2026-01-{idx:02d}"
                    d_row = DimDate(
                        date_key=d_key,
                        full_date=dt_str,
                        day_of_week=idx % 7,
                        day_name="Day",
                        month=1,
                        month_name="January",
                        quarter=1,
                        year=2026,
                        is_weekend=False,
                    )
                    session.add(d_row)

                    session.add(FactStockPrices(
                        company_key=1,
                        date_key=d_key,
                        open_price=40000.0 + idx * 10,
                        high_price=40050.0 + idx * 10,
                        low_price=39950.0 + idx * 10,
                        close_price=40000.0 + idx * 10,
                        adjusted_close=40000.0 + idx * 10,
                        volume=0,
                    ))
                    session.add(FactStockPrices(
                        company_key=2,
                        date_key=d_key,
                        open_price=4000.0 + idx * 5,
                        high_price=4020.0 + idx * 5,
                        low_price=3980.0 + idx * 5,
                        close_price=4000.0 + idx * 5,
                        adjusted_close=4000.0 + idx * 5,
                        volume=1500000,
                    ))

                # Add an event for TCS
                session.add(FactCompanyEvents(
                    event_key=50,
                    company_key=2,
                    event_date_key=20260105,
                    event_category="CONTRACTS",
                    headline="TCS signs multi-year digital transformation deal",
                ))

            service = AnalyticsService(db_manager=test_db)
            betas = service.calculate_all_betas()
            assert len(betas) == 1
            assert betas[0].symbol == "TCS"
            assert betas[0].beta > 0.0

            event_results = service.run_event_studies(persist=True)
            assert len(event_results) == 1
            assert event_results[0].symbol == "TCS"

            df_reactions = service.get_event_reactions_dataframe()
            assert not df_reactions.empty
            assert "abnormal_return_t0" in df_reactions.columns

        finally:
            test_db.engine.dispose()
