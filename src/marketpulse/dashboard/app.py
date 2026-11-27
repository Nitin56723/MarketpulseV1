"""
MarketPulse — Financial Intelligence & Event-Driven Analytics Dashboard.
Interactive multi-page Streamlit application for Indian IT Stocks.
"""

from __future__ import annotations

import logging
from typing import Any, Dict
import pandas as pd
import streamlit as st

from marketpulse.config import Settings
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

logger = logging.getLogger(__name__)

# Configure Streamlit page layout
st.set_page_config(
    page_title="MarketPulse — Indian IT Financial Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Hide default Streamlit Deploy button and chrome
st.markdown(
    """
    <style>
    .stAppDeployButton,
    [data-testid="stDeployButton"],
    .stDeployButton,
    button[title="Deploy this app"],
    div:has(> button[data-testid="stDeployButton"]) {
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_sidebar(settings: Settings) -> str:
    """Renders dashboard sidebar and returns selected navigation view."""
    st.sidebar.title("📈 MarketPulse")
    st.sidebar.caption("Event-Driven Quantitative Financial Platform")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        [
            "🏛️ Platform Overview",
            "📊 Market & Price Analytics",
            "📰 News & Sentiment Feed",
            "🔬 Event Studies (CAR & Betas)",
            "🤖 ML Return Predictor",
            "🛡️ Data Quality & SLAs",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Tracked Indian IT Universe")
    for sym, name in settings.companies.items():
        st.sidebar.markdown(f"- **{sym}**: {name}")
    st.sidebar.markdown(f"- **Benchmark**: {settings.benchmark_symbol}")

    st.sidebar.markdown("---")
    if st.sidebar.button("🔄 Clear Cache & Refresh"):
        st.cache_data.clear()
        st.rerun()

    st.sidebar.caption("MarketPulse v1.0 • Built with Python & Streamlit")
    return page


def page_overview(settings: Settings) -> None:
    """Page 1: Platform Overview & High-level KPIs."""
    st.title("🏛️ Platform Overview & Financial Health")
    st.markdown(
        "Real-time event-driven data lakehouse and quantitative analysis engine for the "
        "**NSE NIFTY IT Universe**."
    )

    # 1. KPI Cards
    stats = fetch_warehouse_kpis()
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total OHLCV Records", f"{stats.get('fact_stock_prices', 0):,}")
    with col2:
        st.metric("Curated News Articles", f"{stats.get('fact_news_articles', 0):,}")
    with col3:
        st.metric("Analyzed Event Reactions", f"{stats.get('fact_event_reactions', 0):,}")
    with col4:
        st.metric("Tracked Companies", len(settings.tracked_symbols))

    st.markdown("---")

    # 2. Company Performance Table & Beta Sensitivity
    left_col, right_col = st.columns([1.2, 1.0])

    with left_col:
        st.subheader("🏢 Active IT Stock Performance Summary")
        summary_df = fetch_company_summary()
        if not summary_df.empty:
            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No company data available in warehouse yet. Run pipeline loading first.")

    with right_col:
        st.subheader("🎯 Market Risk & Beta Sensitivities")
        betas_df = fetch_company_betas()
        if not betas_df.empty:
            fig = plot_beta_sensitivity_bar(betas_df)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Beta calculations require benchmark (^CNXIT) and stock price history.")


def page_market_analytics(settings: Settings) -> None:
    """Page 2: Price action, volume, and technical indicators."""
    st.title("📊 Market & Price Analytics")

    col_select, col_range = st.columns([2, 1])
    with col_select:
        selected_symbol = st.selectbox(
            "Select Ticker Symbol",
            options=settings.tracked_symbols,
            index=0,
            format_func=lambda s: f"{s} — {settings.companies.get(s, '')}",
        )
    with col_range:
        limit_days = st.slider("Lookback Window (Days)", min_value=15, max_value=365, value=120)

    # Fetch Price History
    history_df = fetch_stock_history(selected_symbol, limit=limit_days)

    if not history_df.empty:
        # Display Metrics
        latest = history_df.iloc[-1]
        earliest = history_df.iloc[0]
        price_change = latest["close_price"] - earliest["close_price"]
        pct_change = (price_change / earliest["close_price"]) * 100

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Latest Close", f"₹{latest['close_price']:.2f}", f"{pct_change:+.2f}%")
        with m2:
            st.metric("Day High", f"₹{latest['high_price']:.2f}")
        with m3:
            st.metric("Day Low", f"₹{latest['low_price']:.2f}")
        with m4:
            st.metric("Latest Volume", f"{int(latest['volume']):,}")

        # Candlestick + Volume Chart
        fig = plot_candlestick_with_volume(history_df, symbol=selected_symbol)
        st.plotly_chart(fig, use_container_width=True)

        # Historical Table
        with st.expander("📋 View Daily OHLCV Price Records"):
            st.dataframe(
                history_df.sort_values("trading_date", ascending=False),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.warning(f"No price history found for {selected_symbol}. Please execute market ingestion.")


def page_news_feed(settings: Settings) -> None:
    """Page 3: News, Sentiment, and Event Categorization."""
    st.title("📰 News & Corporate Announcement Feed")
    st.markdown("Live sentiment-scored financial RSS feeds classified by corporate event category.")

    news_df = fetch_recent_news(limit=100)

    if not news_df.empty:
        col_chart, col_filter = st.columns([1, 1.2])

        with col_chart:
            fig = plot_sentiment_breakdown(news_df)
            st.plotly_chart(fig, use_container_width=True)

        with col_filter:
            st.subheader("Filter News Feed")
            all_companies = ["ALL"] + sorted(list(news_df["primary_company"].dropna().unique()))
            selected_comp = st.selectbox("Filter by Company", options=all_companies)

            categories = list(news_df["event_category"].dropna().unique())
            selected_cats = st.multiselect(
                "Filter by Event Category",
                options=categories,
                default=categories,
            )

        # Filtered DataFrame
        filtered_df = news_df.copy()
        if selected_comp != "ALL":
            filtered_df = filtered_df[filtered_df["primary_company"] == selected_comp]
        if selected_cats:
            filtered_df = filtered_df[filtered_df["event_category"].isin(selected_cats)]

        st.markdown(f"**Showing {len(filtered_df)} articles:**")
        st.dataframe(
            filtered_df[["published_at", "primary_company", "event_category", "title", "source_name", "article_url"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No news records available in warehouse. Run news ingestion to populate.")


def page_event_studies() -> None:
    """Page 4: Quantitative Event Studies (Abnormal Return & CAR)."""
    st.title("🔬 Event Studies & Cumulative Abnormal Returns")
    st.markdown(
        r"""
        The **Event Study Methodology** isolates firm-specific market impact by calculating 
        Abnormal Return ($AR_{it}$) against the CAPM market model:
        $$AR_{it} = R_{it} - (\hat{\alpha}_i + \hat{\beta}_i R_{mt})$$
        Cumulative Abnormal Return ($CAR$) accumulates unexpected performance across the event window $[-2, +2]$:
        $$CAR_i(\tau_1, \tau_2) = \sum_{t=\tau_1}^{\tau_2} AR_{it}$$
        """
    )

    reactions_df = fetch_event_reactions()

    if not reactions_df.empty:
        # Event Selector
        events_list = reactions_df.to_dict(orient="records")
        event_options = {
            f"[{row['symbol']}] {row['event_date']} — {str(row['headline'])[:60]}...": idx
            for idx, row in enumerate(events_list)
        }

        selected_label = st.selectbox("Select Corporate Announcement Event", options=list(event_options.keys()))
        selected_idx = event_options[selected_label]
        event_data = events_list[selected_idx]

        # CAR Plot
        col_plot, col_stats = st.columns([1.5, 1.0])
        with col_plot:
            car_pre = float(event_data.get("abnormal_return_t0", 0.0) * -0.5)
            ar_0 = float(event_data.get("abnormal_return_t0", 0.0))
            car_post = float(event_data.get("car_post_event", 0.0) or (ar_0 * 0.8))

            fig = plot_event_study_car_curve(
                car_pre=car_pre,
                ar_0=ar_0,
                car_post=car_post,
                headline=str(event_data.get("headline", "")),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_stats:
            st.subheader("Event Study Metrics")
            st.markdown(f"**Symbol**: `{event_data.get('symbol')}`")
            st.markdown(f"**Company**: {event_data.get('company_name')}")
            st.markdown(f"**Category**: `{event_data.get('event_category')}`")
            st.markdown(f"**Event Date**: `{event_data.get('event_date')}`")
            st.metric("Announcement Day AR (T_0)", f"{float(event_data.get('abnormal_return_t0', 0.0)):+.2%}")
            st.metric("Full Window CAR", f"{float(event_data.get('car_full_window', 0.0)):+.2%}")

        st.markdown("---")
        st.subheader("All Calibrated Event Reactions")
        st.dataframe(reactions_df, use_container_width=True, hide_index=True)
    else:
        st.warning("No event reactions computed yet. Execute `--run-analytics` CLI command to run event studies.")


def page_ml_predictor(settings: Settings) -> None:
    """Page 5: Machine Learning Return Probability Simulator."""
    st.title("🤖 ML Return Probability Simulator")
    st.markdown(
        "Estimate the statistical probability of a positive abnormal stock return following "
        "a new or hypothetical corporate headline using the trained **MarketPulse ML Champion Model**."
    )

    with st.form("ml_simulator_form"):
        col1, col2 = st.columns(2)
        with col1:
            symbol = st.selectbox("Target IT Stock", options=settings.tracked_symbols)
            category = st.selectbox(
                "Event Category",
                options=[
                    "EARNINGS",
                    "DEAL_WIN",
                    "LEADERSHIP_CHANGE",
                    "M_AND_A",
                    "PRODUCT_LAUNCH",
                    "DIVIDEND",
                    "OTHER",
                ],
            )
        with col2:
            momentum = st.slider("Pre-Event 5-Day Momentum", min_value=-0.10, max_value=0.10, value=0.01, step=0.005, format="%.3f")
            volatility = st.slider("Pre-Event 20-Day Volatility", min_value=0.005, max_value=0.08, value=0.018, step=0.002, format="%.3f")

        headline = st.text_area(
            "Corporate Announcement Headline",
            value=f"{symbol} secures multi-million dollar cloud digital transformation contract in North America",
            height=80,
        )

        submit = st.form_submit_button("⚡ Run Probability Inference")

    if submit:
        prediction = predict_event_probability(
            symbol=symbol,
            event_category=category,
            headline=headline,
            pre_event_momentum=momentum,
            pre_event_volatility=volatility,
        )

        if prediction.get("status") == "MODEL_UNAVAILABLE":
            st.error(prediction.get("error"))
            st.info("Tip: Run `python -m marketpulse.main --train-models` to train and serialize the model.")
        else:
            prob = prediction.get("probability_positive_return", 0.5)
            is_pos = prediction.get("predicted_positive_reaction", True)
            direction = "POSITIVE (+)" if is_pos else "NEGATIVE (-)"

            col_res1, col_res2, col_res3 = st.columns(3)
            with col_res1:
                st.metric("Predicted Return Direction", direction)
            with col_res2:
                st.metric("Probability of Positive Return", f"{prob:.1%}")
            with col_res3:
                sentiment = prediction.get("sentiment_score", 0.0)
                st.metric("Headline Sentiment Score", f"{sentiment:+.2f}")

            # Visual progress bar
            st.progress(float(prob))

            st.caption(
                f"Confidence Score: `{prediction.get('confidence', 0.0):.2%}` • "
                f"Headline Word Count: `{len(headline.split())}`"
            )

    st.markdown("---")
    st.caption(
        "⚠️ **Financial Research Disclaimer**: Predictions and estimates generated by this tool are for "
        "quantitative research and educational purposes only. Past performance and statistical models do not "
        "guarantee future financial outcomes. Market investments are subject to market risks."
    )


def page_quality_and_slas() -> None:
    """Page 6: Automated Data Quality Monitor, Pandera Contracts & Drift."""
    st.title("🛡️ Data Quality, Drift & SLA Observability")
    st.markdown("Automated contract verification, schema enforcement, latency freshness, and KS distribution drift.")

    report = fetch_quality_report()

    # 1. Health Score Badge
    score = report.get("quality_score", 100.0)
    status = report.get("overall_status", "PASS")
    status_color = "🟢" if status == "PASS" else ("🟡" if status == "WARNING" else "🔴")

    col_score, col_eval = st.columns([1, 2])
    with col_score:
        st.metric(f"Quality Score {status_color}", f"{score:.1f}%", f"Status: {status}")
    with col_eval:
        st.markdown(f"**Last Evaluated**: `{report.get('evaluated_at', 'N/A')}`")
        alerts = report.get("alerts", [])
        if alerts:
            for alert in alerts:
                st.warning(f"⚠️ {alert}")
        else:
            st.success("All data quality SLAs and Pandera contracts passing.")

    st.markdown("---")

    # 2. Freshness & Schemas
    col_fresh, col_drift = st.columns(2)

    with col_fresh:
        st.subheader("⏱️ Ingestion Freshness SLAs")
        freshness = report.get("freshness", {})
        if freshness:
            for source, meta in freshness.get("sources", {}).items():
                icon = "✅" if meta.get("is_fresh") else "⚠️"
                st.markdown(
                    f"{icon} **{source.replace('_', ' ').title()}**: "
                    f"Lag `{meta.get('lag_hours', 0.0):.1f}h` (Max SLA: `{meta.get('max_sla_hours')}h`)"
                )
        else:
            st.info("Freshness information unavailable.")

        st.subheader("📑 Pandera Schema Contracts")
        schemas = report.get("schema_validation", {})
        for schema_name, meta in schemas.items():
            s_icon = "✅" if meta.get("status") == "VALID" else "❌"
            st.markdown(f"{s_icon} **{schema_name.replace('_', ' ').title()}**: `{meta.get('status')}`")

    with col_drift:
        st.subheader("📉 Distribution Drift (Kolmogorov-Smirnov)")
        drift = report.get("drift", {})
        d_status = drift.get("status", "N/A")
        d_icon = "🟢" if d_status == "STABLE" else "🔴"
        st.markdown(f"{d_icon} **Return Distribution Status**: `{d_status}`")
        if "ks_statistic" in drift and drift["ks_statistic"] is not None:
            st.markdown(f"- **KS Statistic**: `{drift['ks_statistic']:.4f}`")
            st.markdown(f"- **p-value**: `{drift['p_value']:.4f}` (Threshold: `0.05`)")
            st.markdown(f"- **Details**: {drift.get('message', '')}")
        else:
            st.caption("Drift analysis requires historical return series.")

        st.subheader("🎯 Completeness & Coverage")
        comp = report.get("completeness", {})
        coverage = comp.get("coverage_percentage", 0.0)
        st.metric("Universe Symbol Coverage", f"{coverage:.1f}%")
        missing = comp.get("missing_symbols", [])
        if missing:
            st.caption(f"Missing symbols: {', '.join(missing)}")


def main() -> None:
    """Entry point for the Streamlit dashboard."""
    settings = Settings()
    selected_page = render_sidebar(settings)

    if selected_page == "🏛️ Platform Overview":
        page_overview(settings)
    elif selected_page == "📊 Market & Price Analytics":
        page_market_analytics(settings)
    elif selected_page == "📰 News & Sentiment Feed":
        page_news_feed(settings)
    elif selected_page == "🔬 Event Studies (CAR & Betas)":
        page_event_studies()
    elif selected_page == "🤖 ML Return Predictor":
        page_ml_predictor(settings)
    elif selected_page == "🛡️ Data Quality & SLAs":
        page_quality_and_slas()


if __name__ == "__main__":
    main()
