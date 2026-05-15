"""
agents/market_data.py
Market Data Agent — powered by AutoGen.

Executes all "market_data" sub-tasks from the Planner's plan.
Uses yfinance and DuckDuckGo tools to gather real financial data and news.
"""

from __future__ import annotations
import os
import json
from dotenv import load_dotenv
from tools.finance import get_stock_summary, get_recent_earnings, get_price_history, extract_tickers
from tools.search import search_financial_news, search_web
from graph.state import ResearchState
from utils.llm import get_llm
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

llm = get_llm(temperature=0.1)

MARKET_DATA_SYSTEM_PROMPT = """You are a financial market data specialist.
You have access to real financial data that has already been fetched for you.
Your job is to organize and summarize this data clearly and factually.

Present the data in a structured format:
1. Stock Data (prices, valuation metrics, growth rates)
2. Recent News Headlines (most relevant ones)
3. Key Data Points to highlight for the analyst

Be factual and precise. Do not interpret or editorialize — just organize the data.
Flag any data that appears missing or unavailable.
"""


def _fetch_data_for_tasks(tasks: list[dict]) -> dict:
    """
    Execute data fetching for all market_data tasks using real tools.
    """
    collected = {
        "stock_data": {},
        "price_history": {},
        "earnings": {},
        "news": [],
        "web_results": [],
    }

    for task in tasks:
        instruction = task.get("instruction", "")

        # Extract tickers mentioned in the instruction
        tickers = extract_tickers(instruction)

        for ticker in tickers:
            if ticker not in collected["stock_data"]:
                print(f"  [Market Data] Fetching stock data for {ticker}...")
                collected["stock_data"][ticker] = get_stock_summary(ticker)
                collected["price_history"][ticker] = get_price_history(ticker, period="6mo")
                collected["earnings"][ticker] = get_recent_earnings(ticker)

        # Always do a news search based on the instruction
        print(f"  [Market Data] Searching news: {instruction[:60]}...")
        news = search_financial_news(instruction, max_results=5)
        collected["news"].extend(news)

    # Deduplicate news by title
    seen = set()
    deduped_news = []
    for item in collected["news"]:
        t = item.get("title", "")
        if t and t not in seen:
            seen.add(t)
            deduped_news.append(item)
    collected["news"] = deduped_news[:10]

    return collected


def market_data_node(state: ResearchState) -> ResearchState:
    """
    LangGraph node: Market Data Agent.
    Fetches all financial data for market_data sub-tasks and summarizes.
    """
    plan = state.get("plan", [])
    query = state["query"]

    # Filter to market_data tasks
    data_tasks = [t for t in plan if t.get("agent") == "market_data"]
    if not data_tasks:
        data_tasks = [{"instruction": query}]

    print(f"\n[Market Data Agent] Executing {len(data_tasks)} data task(s)...")

    # Fetch real data using tools
    raw_data = _fetch_data_for_tasks(data_tasks)

    # Use Claude to organize and summarize the fetched data
    data_str = json.dumps(raw_data, indent=2, default=str)
    task_descriptions = "\n".join(f"- {t['instruction']}" for t in data_tasks)

    messages = [
        SystemMessage(content=MARKET_DATA_SYSTEM_PROMPT),
        HumanMessage(content=f"""
Tasks assigned:
{task_descriptions}

Raw data fetched:
{data_str[:6000]}

Please organize this into a clean, structured market data summary.
"""),
    ]

    response = llm.invoke(messages)
    summary = response.content.strip()

    print(f"[Market Data Agent] Data collection complete.")

    return {**state, "market_data": {"raw": raw_data, "summary": summary}}
