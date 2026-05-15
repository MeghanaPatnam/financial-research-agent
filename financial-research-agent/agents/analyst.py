"""
agents/analyst.py
Analyst Agent — powered by AutoGen conversation pattern.

Interprets the market data collected by the Market Data Agent.
Produces structured financial analysis: valuation, trends, risks, catalysts.
"""

from __future__ import annotations
from graph.state import ResearchState
from utils.llm import get_llm
from langchain_core.messages import HumanMessage, SystemMessage

llm = get_llm(temperature=0.4)

ANALYST_SYSTEM_PROMPT = """You are a senior equity research analyst with deep expertise in 
financial modeling, valuation, and market dynamics.

Your job is to analyze the market data provided and produce a rigorous financial analysis covering:

1. **Valuation Assessment** — Is the stock cheap, fair, or expensive? Compare P/E, P/S, P/B to sector peers and historical averages.
2. **Growth & Momentum** — Revenue and earnings growth trends. Is growth accelerating or decelerating?
3. **Competitive Position** — Market share, moat, industry dynamics.
4. **Risk Factors** — Macro, sector-specific, and company-specific risks.
5. **Catalysts** — Near-term events or trends that could move the stock.
6. **Analyst View** — Your overall assessment (Bullish / Neutral / Bearish) with a brief rationale.

Be specific. Reference actual numbers from the data. Avoid vague statements.
Note any data gaps that limited your analysis.
"""

ANALYST_REVISION_PROMPT = """You are the same senior equity analyst. 
The Critic Agent has reviewed your previous analysis and raised the following issues:

{critique}

Please revise your analysis to address these issues. Be thorough — the Critic will review again.
Keep all sections but strengthen weak areas.
"""


def analyst_node(state: ResearchState) -> ResearchState:
    """
    LangGraph node: Analyst Agent.
    Produces (or revises) financial analysis based on market data and optional critique.
    """
    query = state["query"]
    market_data = state.get("market_data", {})
    critique = state.get("critique", "")
    iteration = state.get("iteration", 0)
    plan = state.get("plan", [])

    data_summary = market_data.get("summary", "No market data available.")
    analyst_tasks = [t for t in plan if t.get("agent") == "analyst"]
    task_descriptions = "\n".join(f"- {t['instruction']}" for t in analyst_tasks) or f"- Analyze: {query}"

    print(f"\n[Analyst Agent] Running analysis (iteration {iteration + 1})...")

    if iteration == 0 or not critique:
        # First-pass analysis
        messages = [
            SystemMessage(content=ANALYST_SYSTEM_PROMPT),
            HumanMessage(content=f"""
Research Query: {query}

Your analysis tasks:
{task_descriptions}

Market Data Summary:
{data_summary}

Produce your full financial analysis now.
"""),
        ]
    else:
        # Revised analysis after critique
        messages = [
            SystemMessage(content=ANALYST_REVISION_PROMPT.format(critique=critique)),
            HumanMessage(content=f"""
Research Query: {query}

Market Data Summary:
{data_summary}

Your previous analysis (to be revised):
{state.get('analysis', '')}

Produce your revised analysis now.
"""),
        ]

    response = llm.invoke(messages)
    analysis = response.content.strip()

    print(f"[Analyst Agent] Analysis complete ({len(analysis)} chars).")

    return {
        **state,
        "analysis": analysis,
        "iteration": iteration + 1,
    }
