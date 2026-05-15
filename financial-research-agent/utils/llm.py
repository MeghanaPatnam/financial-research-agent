"""
utils/llm.py
Anthropic Claude client setup shared across all agents.
"""

import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()


def get_llm(model: str = "claude-sonnet-4-20250514", temperature: float = 0.3) -> ChatAnthropic:
    """
    Returns a configured ChatAnthropic instance.

    Args:
        model: Claude model string.
        temperature: Sampling temperature (lower = more deterministic).

    Returns:
        ChatAnthropic LLM instance.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not set. Copy .env.example to .env and add your key.")

    return ChatAnthropic(
        model=model,
        anthropic_api_key=api_key,
        temperature=temperature,
        max_tokens=4096,
    )
