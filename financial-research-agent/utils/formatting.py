"""
utils/formatting.py
Report formatting helpers for terminal and file output.
"""

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text
from datetime import datetime
import os

console = Console()


def print_banner():
    console.print(Panel.fit(
        "[bold cyan]📈 Financial Market Research Multi-Agent System[/bold cyan]\n"
        "[dim]Powered by LangGraph · AutoGen · Anthropic Claude[/dim]",
        border_style="cyan"
    ))


def print_query(query: str):
    console.print(f"\n[bold yellow]🔍 Research Query:[/bold yellow] {query}\n")


def print_report(report: str):
    console.print("\n" + "─" * 60)
    console.print("[bold green]📄 Final Research Report[/bold green]")
    console.print("─" * 60)
    console.print(Markdown(report))


def save_report(report: str, query: str, output_path: str | None = None) -> str:
    """
    Save the report to a Markdown file.

    Args:
        report: Markdown report string
        query: Original query (used for filename)
        output_path: Optional explicit output path

    Returns:
        Path where the file was saved.
    """
    if output_path is None:
        os.makedirs("outputs", exist_ok=True)
        slug = query[:40].lower().replace(" ", "_").replace("/", "-")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"outputs/{slug}_{timestamp}.md"

    with open(output_path, "w") as f:
        f.write(report)

    console.print(f"\n[dim]💾 Report saved to: {output_path}[/dim]")
    return output_path
