"""
graph/workflow.py
LangGraph workflow definition.

Defines the agent graph with nodes, edges, and conditional routing.

Flow:
  planner → market_data → analyst → critic ──(approved)──→ synthesis
                                       ↑                        │
                                       └──(not approved)────────┘
                                              (loop back)
"""

from __future__ import annotations
from langgraph.graph import StateGraph, END
from graph.state import ResearchState
from agents.planner import planner_node
from agents.market_data import market_data_node
from agents.analyst import analyst_node
from agents.critic import critic_node
from agents.synthesis import synthesis_node


def route_after_critic(state: ResearchState) -> str:
    """
    Conditional edge: after Critic runs, decide next step.
    - If approved → go to synthesis
    - If not approved → loop back to analyst for revision
    """
    if state.get("critique_approved", False):
        return "synthesis"
    return "analyst"


def build_workflow() -> StateGraph:
    """
    Build and compile the LangGraph research workflow.

    Returns:
        Compiled LangGraph app ready for .invoke()
    """
    workflow = StateGraph(ResearchState)

    # Register nodes
    workflow.add_node("planner", planner_node)
    workflow.add_node("market_data", market_data_node)
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("synthesis", synthesis_node)

    # Linear edges
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "market_data")
    workflow.add_edge("market_data", "analyst")
    workflow.add_edge("analyst", "critic")

    # Conditional edge: critic decides whether to loop or proceed
    workflow.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "synthesis": "synthesis",
            "analyst": "analyst",
        },
    )

    workflow.add_edge("synthesis", END)

    return workflow.compile()


# Singleton compiled app
app = build_workflow()
