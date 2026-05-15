"""
tools/search.py
Web search and news tools using DuckDuckGo.
Used by the Market Data Agent to fetch recent financial news.
"""

from __future__ import annotations
from duckduckgo_search import DDGS


def search_financial_news(query: str, max_results: int = 8) -> list[dict]:
    """
    Search for recent financial news related to the query.

    Args:
        query: Search string e.g. "NVIDIA earnings Q4 2024"
        max_results: Number of results to return

    Returns:
        List of dicts with title, body, url, date.
    """
    try:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.news(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "body": r.get("body", ""),
                    "url": r.get("url", ""),
                    "date": r.get("date", ""),
                    "source": r.get("source", ""),
                })
        return results
    except Exception as e:
        return [{"error": str(e)}]


def search_web(query: str, max_results: int = 5) -> list[dict]:
    """
    General web search for financial context.

    Args:
        query: Search string
        max_results: Number of results

    Returns:
        List of dicts with title, body, url.
    """
    try:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "body": r.get("body", ""),
                    "url": r.get("href", ""),
                })
        return results
    except Exception as e:
        return [{"error": str(e)}]
