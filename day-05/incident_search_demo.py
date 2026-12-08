import time
from pathlib import Path
import faiss
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sentence_transformers import SentenceTransformer

console = Console()
RUNBOOK_PATH = Path("data/incident_runbook.md")
INDEX_PATH = Path("day-05/runbook.faiss")


def load_runbook_sections(path: Path):
    """Parse markdown runbook into structured incident chunks."""
    raw = path.read_text(encoding="utf-8").strip()
    sections = []
    for block in raw.split("\n## "):
        block = block.lstrip("# ").strip()
        lines = block.splitlines()
        sections.append({"title": lines[0], "content": "\n".join(lines[1:]).strip()})
    return sections


def build_and_save_index(sections, model):
    texts = [f"{s['title']}\n{s['content']}" for s in sections]
    vecs = model.encode(texts, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(INDEX_PATH))
    return index, vecs.shape[1]


def run_speed_benchmark(dim: int):
    rng = np.random.default_rng(42)
    big_vecs = rng.random((50_000, dim), dtype="float32")
    faiss.normalize_L2(big_vecs)
    q = big_vecs[0:1]

    bench_idx = faiss.IndexFlatIP(dim)
    bench_idx.add(big_vecs)

    # Warm-up (removes one-time thread startup overhead)
    _ = big_vecs @ q.T
    _, _ = bench_idx.search(q, k=5)

    # Average over 20 queries on 50,000 vectors
    t0 = time.perf_counter()
    for _ in range(20):
        _ = np.argsort(big_vecs @ q.T, axis=0)[-5:]
    numpy_ms = ((time.perf_counter() - t0) / 20) * 1000

    t0 = time.perf_counter()
    for _ in range(20):
        _, _ = bench_idx.search(q, k=5)
    faiss_ms = ((time.perf_counter() - t0) / 20) * 1000

    table = Table(title="Benchmark: Day 1 NumPy vs. Day 5 FAISS (50k x 384-d Vectors, Avg of 20)", border_style="magenta")
    table.add_column("Engine", style="bold white")
    table.add_column("Avg Latency", justify="right", style="cyan")
    table.add_column("Speedup", justify="right", style="bold green")
    table.add_row("Pure NumPy (Brute Force)", f"{numpy_ms:.2f} ms", "1.0x")
    table.add_row("FAISS (IndexFlatIP)", f"{faiss_ms:.2f} ms", f"{numpy_ms / faiss_ms:.1f}x faster")
    console.print(table)

def interactive_triage_demo(index, sections, model):
    console.print(Panel.fit(
        "[bold cyan]3 AM On-Call Incident Triage CLI[/bold cyan]\n"
        f"Loaded [green]{index.ntotal}[/green] runbook incidents from [yellow]{INDEX_PATH}[/yellow]\n"
        "Try semantic queries vs. exact error codes (e.g., [bold]PG-53300[/bold] or [bold]ERR_502_UPSTREAM[/bold]). Type 'q' to quit.",
        border_style="cyan",
    ))

    while True:
        query = console.input("\n[bold yellow]Alert / Query > [/bold yellow]").strip()
        if query.lower() in {"q", "quit", "exit"}:
            break
        if not query:
            continue

        t0 = time.perf_counter()
        q_vec = model.encode([query], normalize_embeddings=True).astype("float32")
        scores, idxs = index.search(q_vec, k=2)
        latency_ms = (time.perf_counter() - t0) * 1000

        table = Table(title=f"Top-2 Matches ({latency_ms:.1f} ms)", border_style="green")
        table.add_column("Rank", justify="center", style="bold")
        table.add_column("Incident", style="bold cyan", width=34)
        table.add_column("Cosine", justify="right", style="yellow")
        table.add_column("Remediation Preview", style="white", width=48)

        for rank, (score, idx) in enumerate(zip(scores[0], idxs[0]), 1):
            sec = sections[idx]
            fix_line = [l for l in sec["content"].splitlines() if l.startswith("Fix:")]
            preview = fix_line[0] if fix_line else sec["content"][:80]
            table.add_row(f"#{rank}", sec["title"], f"{score:.4f}", preview)

        console.print(table)


if __name__ == "__main__":
    model = SentenceTransformer("all-MiniLM-L6-v2")
    sections = load_runbook_sections(RUNBOOK_PATH)
    index, dim = build_and_save_index(sections, model)

    run_speed_benchmark(dim)
    interactive_triage_demo(index, sections, model)