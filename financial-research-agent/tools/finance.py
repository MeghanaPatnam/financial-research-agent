"""
tools/finance.py
Financial data tools powered by yfinance.
Used by the Market Data Agent to fetch prices, fundamentals, and earnings.
"""

from __future__ import annotations
import yfinance as yf


def get_stock_summary(ticker: str) -> dict:
    """
    Fetch key price and fundamental data for a stock ticker.

    Args:
        ticker: Stock symbol e.g. 'AAPL', 'NVDA'

    Returns:
        Dict with price, valuation, and growth metrics.
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        return {
            "ticker": ticker.upper(),
            "company_name": info.get("longName", "N/A"),
            "current_price": info.get("currentPrice") or info.get("regularMarketPrice", "N/A"),
            "52w_high": info.get("fiftyTwoWeekHigh", "N/A"),
            "52w_low": info.get("fiftyTwoWeekLow", "N/A"),
            "market_cap": info.get("marketCap", "N/A"),
            "forward_pe": info.get("forwardPE", "N/A"),
            "trailing_pe": info.get("trailingPE", "N/A"),
            "pb_ratio": info.get("priceToBook", "N/A"),
            "ps_ratio": info.get("priceToSalesTrailing12Months", "N/A"),
            "revenue_growth": info.get("revenueGrowth", "N/A"),
            "earnings_growth": info.get("earningsGrowth", "N/A"),
            "profit_margin": info.get("profitMargins", "N/A"),
            "debt_to_equity": info.get("debtToEquity", "N/A"),
            "free_cashflow": info.get("freeCashflow", "N/A"),
            "analyst_target_price": info.get("targetMeanPrice", "N/A"),
            "recommendation": info.get("recommendationKey", "N/A"),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "summary": info.get("longBusinessSummary", "N/A")[:500] + "..." if info.get("longBusinessSummary") else "N/A",
        }
    except Exception as e:
        return {"error": str(e), "ticker": ticker}


def get_recent_earnings(ticker: str) -> dict:
    """
    Fetch the most recent quarterly earnings data.

    Args:
        ticker: Stock symbol

    Returns:
        Dict with recent quarterly financials.
    """
    try:
        stock = yf.Ticker(ticker)
        earnings = stock.quarterly_financials

        if earnings is None or earnings.empty:
            return {"error": "No earnings data available", "ticker": ticker}

        # Get last 4 quarters
        recent = earnings.iloc[:, :4]
        return {
            "ticker": ticker.upper(),
            "quarterly_financials": recent.to_dict(),
        }
    except Exception as e:
        return {"error": str(e), "ticker": ticker}


def get_price_history(ticker: str, period: str = "6mo") -> dict:
    """
    Fetch historical price data.

    Args:
        ticker: Stock symbol
        period: e.g. '1mo', '6mo', '1y', '2y'

    Returns:
        Dict with OHLCV data summary.
    """
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period)

        if hist.empty:
            return {"error": "No history available", "ticker": ticker}

        return {
            "ticker": ticker.upper(),
            "period": period,
            "start_date": str(hist.index[0].date()),
            "end_date": str(hist.index[-1].date()),
            "start_price": round(hist["Close"].iloc[0], 2),
            "end_price": round(hist["Close"].iloc[-1], 2),
            "pct_change": round((hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1) * 100, 2),
            "avg_volume": int(hist["Volume"].mean()),
            "max_price": round(hist["High"].max(), 2),
            "min_price": round(hist["Low"].min(), 2),
        }
    except Exception as e:
        return {"error": str(e), "ticker": ticker}


def extract_tickers(text: str) -> list[str]:
    """
    Attempt to extract stock tickers from a query string.
    Looks for known patterns like $AAPL or all-caps words 2-5 chars long.
    """
    import re
    # Match $TICKER pattern
    dollar_tickers = re.findall(r'\$([A-Z]{1,5})', text)
    # Match standalone ALL CAPS words 2-5 chars (rough heuristic)
    caps_words = re.findall(r'\b([A-Z]{2,5})\b', text)

    # Common false positives to filter
    noise = {"AI", "US", "EV", "IPO", "ETF", "GDP", "CEO", "CFO", "PE", "Q1", "Q2", "Q3", "Q4", "YoY", "QoQ"}
    candidates = list(dict.fromkeys(dollar_tickers + [w for w in caps_words if w not in noise]))
    return candidates[:5]  # Return up to 5
