from pathlib import Path
import faiss
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

ARCHITECTURE = """
[bold cyan]1. INGESTION (Days 2 & 4)[/bold cyan]
   data/incident_runbook.md ──▶ Token-Aware Chunking (tiktoken: o200k_base)
                                      │
[bold green]2. VECTOR STORE (Days 1 & 5)[/bold green]          ▼
   all-MiniLM-L6-v2 (384-d, L2-Norm) ──▶ FAISS IndexFlatIP (day-05/runbook.faiss)
                                      │
[bold yellow]3. GUARDRAIL & GENERATION (Days 3 & 6)[/bold yellow] ▼
   Query ──▶ Cosine Search ──▶ Score >= 0.35? ──[No]──▶ Abstain ($0 LLM cost)
                                   │ [Yes]
                                   ▼
                     Gemini 3.5 Flash-Lite + Pydantic Schema ──▶ Cited Answer
"""


def run_audit():
    runbook = Path("data/incident_runbook.md")
    faiss_file = Path("day-05/runbook.faiss")

    vec_count, vec_dim = 0, 0
    if faiss_file.exists():
        idx = faiss.read_index(str(faiss_file))
        vec_count, vec_dim = idx.ntotal, idx.d

    console.print(Panel(ARCHITECTURE.strip(), title="Week 1 Production RAG Architecture (Days 1–6)", border_style="cyan"))

    table = Table(title="Week 1 Engineering Stack & Artifact Audit", border_style="green")
    table.add_column("Day", justify="center", style="bold cyan")
    table.add_column("Module / Focus", style="bold white")
    table.add_column("Production Role", style="white")
    table.add_column("Status", justify="center", style="bold green")

    modules = [
        ("Day 1", "day-01/cosine_search.py", "NumPy cosine similarity math baseline", "VERIFIED"),
        ("Day 2", "day-02/token_cost_calculator.py", "BPE token counting & API cost budgeting", "VERIFIED"),
        ("Day 3", "day-03/structured_output.py", "Pydantic JSON schema & retry validation", "VERIFIED"),
        ("Day 4", "day-04/chunking_shootout.py", "Token-aware sentence chunking + overlap", "VERIFIED"),
        ("Day 5", "day-05/incident_search_demo.py", f"FAISS index on disk ({vec_count} vecs, {vec_dim}-d)", "LIVE" if vec_count else "MISSING"),
        ("Day 6", "day-06/rag_from_scratch.py", "Scratch RAG + pre-LLM abstention guardrail", "VERIFIED"),
    ]

    for day, path, role, status in modules:
        exists = Path(path).exists()
        badge = f"[green]{status}[/green]" if exists else "[red]MISSING[/red]"
        table.add_row(day, path, role, badge)

    console.print(table)

    console.print(Panel.fit(
        f"[bold yellow]Known Week 1 Bottleneck (Target for Week 2):[/bold yellow]\n"
        f"• Runbook loaded: [green]{runbook.exists()}[/green] | Indexed vectors: [green]{vec_count}[/green]\n"
        "• Dense vectors struggle with exact error codes (e.g., [bold]PG-53300[/bold], [bold]ERR_502_UPSTREAM[/bold]).\n"
        "• [bold cyan]Week 2 Plan:[/bold cyan] BM25 + Vector Hybrid Search (RRF) → Cross-Encoder Reranking → Automated RAG Evals.",
        border_style="yellow",
    ))


if __name__ == "__main__":
    run_audit()