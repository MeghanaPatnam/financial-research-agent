"""
main.py
Entry point for the Financial Market Research Multi-Agent System.

Usage:
    python main.py                                          # Interactive mode
    python main.py --query "Analyze Apple's valuation"     # Single query
    python main.py --query "..." --output outputs/report.md # Save to file
"""

import typer
from dotenv import load_dotenv
from graph.workflow import app
from graph.state import ResearchState
from utils.formatting import print_banner, print_query, print_report, save_report

load_dotenv()

cli = typer.Typer(add_completion=False)


def run_research(query: str, output: str | None = None) -> str:
    """
    Run the full multi-agent research pipeline for a given query.

    Args:
        query: Financial research question
        output: Optional path to save the report

    Returns:
        Final report string
    """
    print_query(query)

    # Initialize state
    initial_state: ResearchState = {
        "query": query,
        "plan": [],
        "market_data": {},
        "analysis": "",
        "critique": "",
        "critique_approved": False,
        "iteration": 0,
        "report": "",
        "messages": [],
    }

    # Run the LangGraph workflow
    final_state = app.invoke(initial_state)

    report = final_state.get("report", "No report generated.")
    print_report(report)

    if output:
        save_report(report, query, output_path=output)
    else:
        save_report(report, query)

    return report


@cli.command()
def main(
    query: str = typer.Option(None, "--query", "-q", help="Financial research query"),
    output: str = typer.Option(None, "--output", "-o", help="Output file path for the report"),
):
    """
    📈 Financial Market Research Multi-Agent System

    Run a financial research query through a pipeline of specialized AI agents:
    Planner → Market Data → Analyst → Critic → Synthesis
    """
    print_banner()

    if query:
        run_research(query, output)
    else:
        # Interactive mode
        print("\n[Interactive Mode] Type your financial research question below.")
        print("Examples:")
        print("  - Analyze NVIDIA's valuation in the context of AI demand")
        print("  - What are the macro risks for tech stocks heading into 2025?")
        print("  - Compare Apple and Microsoft on growth and profitability")
        print("  - Should I be concerned about Tesla's competitive position?\n")

        while True:
            try:
                query = input("🔍 Query (or 'quit' to exit): ").strip()
                if query.lower() in ("quit", "exit", "q"):
                    print("Goodbye!")
                    break
                if not query:
                    continue
                run_research(query, output)
                print("\n" + "─" * 60 + "\n")
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break


if __name__ == "__main__":
    cli()
