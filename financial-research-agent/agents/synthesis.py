"""
agents/synthesis.py
Synthesis Agent — LangGraph node.

Receives all agent outputs and produces the final structured
research report in clean Markdown.
"""

from __future__ import annotations
from datetime import date
from graph.state import ResearchState
from utils.llm import get_llm
from langchain_core.messages import HumanMessage, SystemMessage

llm = get_llm(temperature=0.3)

SYNTHESIS_SYSTEM_PROMPT = """You are a financial research report writer.
You receive the work of multiple specialized agents and synthesize it into a 
clean, professional research report.

Your report MUST follow this exact structure:

---
# Financial Research Report: {title}
**Date:** {date}
**Query:** {query}

## Executive Summary
2-3 sentence summary of the key finding and overall view.

## Market Data Overview
Key metrics and data points (prices, valuations, growth rates, recent news highlights).

## Financial Analysis
### Valuation
### Growth & Momentum  
### Competitive Position
### Risk Factors
### Catalysts

## Analyst View
Overall stance (Bullish / Neutral / Bearish) with clear rationale.

## Key Risks to This View
What would change the conclusion.

## Data Sources & Limitations
What data was used; any notable gaps.
---

Write in professional but accessible language. Use bullet points for lists.
Include actual numbers wherever available. Be direct and conclusive.
"""


def synthesis_node(state: ResearchState) -> ResearchState:
    """
    LangGraph node: Synthesis Agent.
    Writes the final research report from all agent outputs.
    """
    query = state["query"]
    market_data = state.get("market_data", {})
    analysis = state.get("analysis", "")
    critique = state.get("critique", "")

    data_summary = market_data.get("summary", "No market data available.")
    today = date.today().strftime("%B %d, %Y")

    print(f"\n[Synthesis Agent] Writing final research report...")

    messages = [
        SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
        HumanMessage(content=f"""
Today's date: {today}
Research query: {query}

--- MARKET DATA SUMMARY ---
{data_summary}

--- ANALYST ANALYSIS ---
{analysis}

--- CRITIC NOTES (for context, do not include verbatim) ---
{critique[:500]}

Now write the complete, final research report following the template exactly.
"""),
    ]

    response = llm.invoke(messages)
    report = response.content.strip()

    print(f"[Synthesis Agent] Report complete ({len(report)} chars).")

    return {**state, "report": report}
