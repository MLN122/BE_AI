"""Interactive Q&A chatbot for the Political Economy RAG system.

Usage:
    python app.py

Run `python pipeline.py` first to index documents into ChromaDB.
"""
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from src.config import ANTHROPIC_API_KEY, DATA_DIR
from src.ingest import list_indexed_sources
from src.chatbot import PoliticalEconomyChatbot

console = Console()

BANNER = """[bold cyan]Political Economy RAG Chatbot[/bold cyan]
[dim]Powered by Claude + ChromaDB · sentence-transformers embeddings[/dim]"""

COMMANDS = (
    "[bold]quit[/bold]    – exit\n"
    "[bold]reset[/bold]   – clear conversation history\n"
    "[bold]list[/bold]    – show indexed source documents\n"
    "[bold]sources[/bold] – toggle retrieved-sources table"
)


def _sources_table(chunks: list) -> None:
    table = Table(show_header=True, header_style="bold cyan", box=None)
    table.add_column("#", style="dim", width=3)
    table.add_column("Source", style="green")
    table.add_column("Similarity", justify="right", style="yellow")
    for i, c in enumerate(chunks, 1):
        table.add_row(str(i), c["source"], f"{c['score']:.1%}")
    console.print(table)


def run_list() -> None:
    sources = list_indexed_sources()
    if not sources:
        console.print(
            "[dim]No documents indexed. Run [bold]python pipeline.py[/bold] to index documents.[/dim]"
        )
        return
    table = Table(title="Indexed Documents", show_header=True, header_style="bold cyan")
    table.add_column("#", style="dim", width=4)
    table.add_column("Filename", style="green")
    for i, s in enumerate(sources, 1):
        table.add_row(str(i), s)
    console.print(table)


def main() -> None:
    console.print(Panel.fit(BANNER, border_style="cyan"))
    console.print()

    if not ANTHROPIC_API_KEY:
        console.print(
            "[red]Error:[/red] ANTHROPIC_API_KEY is not set.\n"
            "Create a [bold].env[/bold] file with:\n\n"
            "  ANTHROPIC_API_KEY=sk-ant-..."
        )
        sys.exit(1)

    sources = list_indexed_sources()
    if not sources:
        console.print(
            f"\n[yellow]Warning:[/yellow] No documents indexed. "
            f"Run [bold]python pipeline.py[/bold] first to index files from "
            f"[bold]{DATA_DIR}[/bold].\n"
        )
    else:
        console.print(
            f"[dim]{len(sources)} document(s) in index. Type [bold]list[/bold] to see them.[/dim]\n"
        )

    console.print(Panel(COMMANDS, title="Commands", border_style="dim", expand=False))
    console.print()

    bot = PoliticalEconomyChatbot()
    show_sources = True

    while True:
        try:
            user_input = Prompt.ask("[bold blue]You[/bold blue]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue

        cmd = user_input.lower()

        if cmd in ("quit", "exit", "q"):
            console.print("[dim]Goodbye.[/dim]")
            break

        if cmd == "reset":
            bot.reset()
            console.print("[green]Conversation history cleared.[/green]\n")
            continue

        if cmd == "list":
            run_list()
            console.print()
            continue

        if cmd == "sources":
            show_sources = not show_sources
            state = "on" if show_sources else "off"
            console.print(f"[dim]Source display {state}.[/dim]\n")
            continue

        with console.status("[bold green]Thinking...[/bold green]"):
            reply, chunks = bot.chat(user_input)

        console.print(f"\n[bold green]Assistant[/bold green] [dim](turn {bot.turn_count})[/dim]")
        console.print(Markdown(reply))

        if show_sources and chunks:
            console.print()
            _sources_table(chunks)

        console.print()


if __name__ == "__main__":
    main()
