"""
agents/planner.py
Planner Agent — LangGraph node.

Receives the user's financial research query and uses Claude to decompose it
into structured sub-tasks, each assigned to a specific downstream agent.
"""

from __future__ import annotations
import json
from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm import get_llm
from graph.state import ResearchState

llm = get_llm(temperature=0.2)

PLANNER_SYSTEM_PROMPT = """You are a senior financial research planner. 
Your job is to decompose a financial or market research query into clear, actionable sub-tasks.

You must return a JSON array of sub-tasks. Each sub-task has:
- "task_id": short unique ID (e.g. "t1", "t2")
- "agent": one of ["market_data", "analyst"]  
- "instruction": specific instruction for that agent
- "priority": "high" | "medium" | "low"

Rules:
- Always include at least one "market_data" task (fetch data first)
- Always include at least one "analyst" task (interpret the data)
- Be specific — name tickers, timeframes, metrics where relevant
- Return ONLY valid JSON, no preamble or explanation

Example output:
[
  {"task_id": "t1", "agent": "market_data", "instruction": "Fetch current price, P/E ratio, revenue growth, and last 6 months price history for NVDA.", "priority": "high"},
  {"task_id": "t2", "agent": "market_data", "instruction": "Search for recent news about NVIDIA earnings and AI chip demand in the last 30 days.", "priority": "high"},
  {"task_id": "t3", "agent": "analyst", "instruction": "Analyze NVDA's valuation relative to sector peers. Assess whether current P/E is justified by growth rates.", "priority": "high"},
  {"task_id": "t4", "agent": "analyst", "instruction": "Identify key risks and catalysts for NVDA over the next 6-12 months.", "priority": "medium"}
]
"""


def planner_node(state: ResearchState) -> ResearchState:
    """
    LangGraph node: Planner Agent.
    Decomposes the query into sub-tasks and writes them to state.
    """
    query = state["query"]

    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"Research query: {query}"),
    ]

    response = llm.invoke(messages)
    raw = response.content.strip()

    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        plan = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: generic plan
        plan = [
            {"task_id": "t1", "agent": "market_data", "instruction": f"Gather all relevant financial data for: {query}", "priority": "high"},
            {"task_id": "t2", "agent": "analyst", "instruction": f"Analyze the financial data and provide insights for: {query}", "priority": "high"},
        ]

    print(f"\n[Planner] Decomposed into {len(plan)} sub-tasks:")
    for task in plan:
        print(f"  [{task['agent'].upper()}] {task['instruction'][:80]}...")

    return {**state, "plan": plan}
