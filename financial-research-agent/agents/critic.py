"""
agents/critic.py
Critic Agent — powered by AutoGen conversation pattern.

Reviews the Analyst's output for logical gaps, missing context,
unsupported claims, and weak reasoning. Decides whether to approve
or send back for revision.
"""

from __future__ import annotations
import os
from graph.state import ResearchState
from utils.llm import get_llm
from langchain_core.messages import HumanMessage, SystemMessage

llm = get_llm(temperature=0.3)

MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "3"))

CRITIC_SYSTEM_PROMPT = """You are a rigorous financial research critic and quality controller.
Your job is to review a financial analyst's output and identify weaknesses.

Check for:
1. **Unsupported claims** — Assertions not backed by the data provided
2. **Missing analysis** — Important dimensions that weren't addressed
3. **Logical errors** — Contradictions or flawed reasoning
4. **Data gaps** — Key metrics that should have been discussed but weren't
5. **Vague language** — Non-specific statements that lack actionable insight
6. **Balanced view** — Is the analysis one-sided? Are counterarguments considered?

Your response MUST follow this exact format:

APPROVED: [YES or NO]

ISSUES FOUND:
- [Issue 1]
- [Issue 2]
...

REQUIRED REVISIONS:
- [Specific revision 1]
- [Specific revision 2]
...

OVERALL QUALITY: [STRONG / ADEQUATE / WEAK]

If the analysis is solid and covers the query well, set APPROVED: YES even if minor improvements exist.
Set APPROVED: NO only if there are significant gaps or errors that materially affect the conclusion.
"""


def _parse_approval(critique_text: str) -> bool:
    """Extract APPROVED: YES/NO from critic output."""
    for line in critique_text.upper().split("\n"):
        if line.startswith("APPROVED:"):
            return "YES" in line
    return False


def critic_node(state: ResearchState) -> ResearchState:
    """
    LangGraph node: Critic Agent.
    Reviews the analyst's output and decides to approve or request revision.
    """
    query = state["query"]
    analysis = state.get("analysis", "")
    iteration = state.get("iteration", 0)
    market_data = state.get("market_data", {})
    data_summary = market_data.get("summary", "")

    print(f"\n[Critic Agent] Reviewing analysis (iteration {iteration})...")

    # Auto-approve if we've hit max iterations
    if iteration >= MAX_ITERATIONS:
        print(f"[Critic Agent] Max iterations ({MAX_ITERATIONS}) reached. Auto-approving.")
        return {
            **state,
            "critique": "Max iterations reached. Analysis accepted as-is.",
            "critique_approved": True,
        }

    messages = [
        SystemMessage(content=CRITIC_SYSTEM_PROMPT),
        HumanMessage(content=f"""
Original Research Query: {query}

Market Data Available:
{data_summary[:2000]}

Analyst's Output to Review:
{analysis}

Provide your critique now.
"""),
    ]

    response = llm.invoke(messages)
    critique = response.content.strip()
    approved = _parse_approval(critique)

    status = "✅ APPROVED" if approved else "🔄 NEEDS REVISION"
    print(f"[Critic Agent] {status}")
    if not approved:
        print(f"[Critic Agent] Sending back for revision...")

    return {
        **state,
        "critique": critique,
        "critique_approved": approved,
    }
