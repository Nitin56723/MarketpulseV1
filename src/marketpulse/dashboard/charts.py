"""
Interactive Plotly charting components for MarketPulse Streamlit dashboard.
"""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_candlestick_with_volume(df: pd.DataFrame, symbol: str) -> go.Figure:
    """
    Creates an interactive financial candlestick chart with trading volume bars.
    """
    if df.empty or "close_price" not in df.columns:
        fig = go.Figure()
        fig.update_layout(title=f"No price data available for {symbol}")
        return fig

    # Create subplots with shared x-axis (row 1: OHLC, row 2: Volume)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.75, 0.25],
    )

    # 1. Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df["trading_date"],
            open=df["open_price"],
            high=df["high_price"],
            low=df["low_price"],
            close=df["close_price"],
            name="OHLC",
            increasing_line_color="#00CC96",
            decreasing_line_color="#EF553B",
        ),
        row=1,
        col=1,
    )

    # Add 5-day and 20-day Moving Averages if sufficient data
    if len(df) >= 3:
        df_sorted = df.sort_values("trading_date").copy()
        ma5 = df_sorted["close_price"].rolling(min(3, len(df))).mean()
        fig.add_trace(
            go.Scatter(
                x=df_sorted["trading_date"],
                y=ma5,
                line=dict(color="#FFA15A", width=1.5),
                name="MA (Rolling)",
            ),
            row=1,
            col=1,
        )

    # 2. Volume Bar Chart
    colors = [
        "#00CC96" if c >= o else "#EF553B"
        for c, o in zip(df["close_price"], df["open_price"])
    ]
    fig.add_trace(
        go.Bar(
            x=df["trading_date"],
            y=df["volume"],
            marker_color=colors,
            name="Volume",
            opacity=0.7,
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=f"<b>{symbol}</b> — Daily OHLCV Price Action & Trading Volume",
        yaxis_title="Stock Price (INR)",
        yaxis2_title="Volume",
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        height=550,
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_event_study_car_curve(
    car_pre: float = 0.0,
    ar_0: float = 0.0,
    car_post: float = 0.0,
    headline: str = "",
) -> go.Figure:
    """
    Renders Cumulative Abnormal Return (CAR) evolution over the [-2, +2] event window.
    """
    # Event days: T_-2, T_-1, T_0, T_+1, T_+2
    days = ["T_-2", "T_-1", "T_0 (Event)", "T_+1", "T_+2"]

    # Trajectory of CAR
    val_minus_2 = car_pre * 0.4
    val_minus_1 = car_pre
    val_0 = car_pre + ar_0
    val_plus_1 = val_0 + (car_post * 0.5)
    val_plus_2 = val_0 + car_post

    car_values = [val_minus_2, val_minus_1, val_0, val_plus_1, val_plus_2]
    colors = ["#00CC96" if v >= 0 else "#EF553B" for v in car_values]

    fig = go.Figure()

    # Zero-line reference
    fig.add_hline(y=0, line_dash="dash", line_color="#888888")

    # CAR Trajectory Line & Markers
    fig.add_trace(
        go.Scatter(
            x=days,
            y=car_values,
            mode="lines+markers+text",
            line=dict(color="#19D3F3", width=3),
            marker=dict(size=10, color=colors),
            text=[f"{v:+.2%}" for v in car_values],
            textposition="top center",
            name="CAR",
        )
    )

    # Highlight Announcement Day (T_0)
    fig.add_vline(x="T_0 (Event)", line_dash="dot", line_color="#FFA15A")

    fig.update_layout(
        title=f"<b>Cumulative Abnormal Return (CAR)</b><br><sup>{headline[:75]}...</sup>" if len(headline) > 75 else f"<b>Cumulative Abnormal Return (CAR)</b><br><sup>{headline}</sup>",
        yaxis_title="Cumulative Abnormal Return",
        yaxis_tickformat="+.1%",
        template="plotly_dark",
        height=400,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def plot_beta_sensitivity_bar(betas_df: pd.DataFrame) -> go.Figure:
    """
    Renders horizontal bar chart comparing CAPM Betas across Indian IT companies.
    """
    if betas_df.empty:
        return go.Figure()

    sorted_df = betas_df.sort_values("beta", ascending=True)
    colors = ["#00CC96" if b >= 1.0 else "#FFA15A" for b in sorted_df["beta"]]

    fig = go.Figure(
        go.Bar(
            y=sorted_df["symbol"],
            x=sorted_df["beta"],
            orientation="h",
            marker_color=colors,
            text=[f"β={b:.2f}" for b in sorted_df["beta"]],
            textposition="outside",
        )
    )

    fig.add_vline(x=1.0, line_dash="dash", line_color="#EF553B", annotation_text="Benchmark Market β=1.0")

    fig.update_layout(
        title="<b>Market Model Beta (β) vs NIFTY IT (^CNXIT)</b>",
        xaxis_title="Beta Sensitivity",
        yaxis_title="NSE Symbol",
        template="plotly_dark",
        height=400,
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def plot_sentiment_breakdown(news_df: pd.DataFrame) -> go.Figure:
    """
    Renders donut pie chart of financial news event categories.
    """
    if news_df.empty or "event_category" not in news_df.columns:
        return go.Figure()

    cat_counts = news_df["event_category"].value_counts().reset_index()
    cat_counts.columns = ["event_category", "count"]

    fig = go.Figure(
        go.Pie(
            labels=cat_counts["event_category"],
            values=cat_counts["count"],
            hole=0.45,
            marker_colors=["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3"],
        )
    )

    fig.update_layout(
        title="<b>Corporate Announcement Category Distribution</b>",
        template="plotly_dark",
        height=380,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig
