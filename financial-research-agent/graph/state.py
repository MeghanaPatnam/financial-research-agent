"""
graph/state.py
Shared state schema for the LangGraph workflow.
All agents read from and write to this state object.
"""

from typing import Annotated, Any
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class ResearchState(TypedDict):
    """
    Shared state passed between all nodes in the LangGraph workflow.
    """

    # The original user query
    query: str

    # Planner output: list of sub-tasks with assigned agents
    plan: list[dict[str, str]]

    # Market Data Agent output: raw financial data and news
    market_data: dict[str, Any]

    # Analyst Agent output: interpretation, trends, signals
    analysis: str

    # Critic Agent output: issues found, missing context, flags
    critique: str

    # Whether the Critic approved the analysis (triggers synthesis)
    critique_approved: bool

    # Number of Analyst→Critic loops so far
    iteration: int

    # Final synthesized research report (Markdown)
    report: str

    # Conversation messages (for multi-turn agent chat via AutoGen)
    messages: Annotated[list, add_messages]
