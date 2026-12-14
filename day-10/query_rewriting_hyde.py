import os
import time
from pathlib import Path
import faiss
from google import genai
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sentence_transformers import SentenceTransformer

console = Console()
RUNBOOK_PATH = Path("data/incident_runbook.md")
INDEX_PATH = Path("day-05/runbook.faiss")
MIN_SCORE = 0.35  # Day 6 abstention guardrail threshold

if not os.getenv("GEMINI_API_KEY"):
    console.print("[bold red]Missing GEMINI_API_KEY![/bold red] Run: $env:GEMINI_API_KEY='your_key'")
    raise SystemExit(1)

client = genai.Client()
embedder = SentenceTransformer("all-MiniLM-L6-v2")


def load_sections(path: Path):
    raw = path.read_text(encoding="utf-8").strip()
    sections = []
    for block in raw.split("\n## "):
        block = block.lstrip("# ").strip()
        lines = block.splitlines()
        inc_id = lines[0].split(":")[0].strip()
        sections.append({"id": inc_id, "title": lines[0], "text": block})
    return sections


def search_faiss(text: str, index, sections):
    q_vec = embedder.encode([text], normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(q_vec, k=1)
    best_idx = int(idxs[0][0])
    return sections[best_idx]["id"], float(scores[0][0])


def rewrite_query(vague_query: str) -> str:
    prompt = (
        "Rewrite this vague user support/Slack message into a concise technical SRE search query "
        "(max 12 words, include likely backend/infra terms, no quotes or bullets):\n\n"
        f"{vague_query}"
    )
    resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    return resp.text.strip().replace("\n", " ")


def generate_hyde_doc(vague_query: str) -> str:
    prompt = (
        "Write a brief hypothetical 2-line production incident runbook entry matching this user report.\n"
        "Format strictly as:\nSymptom: <one technical line>\nCause: <one technical line>\n\n"
        f"User report: {vague_query}"
    )
    resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    return resp.text.strip()


if __name__ == "__main__":
    sections = load_sections(RUNBOOK_PATH)
    index = faiss.read_index(str(INDEX_PATH))

    # Realistic vague, panicked 3 AM Slack messages (minimal keyword overlap)
    vague_suite = [
        ("the site is lagging hard during rush hour even though server cpu looks bored", "INC-101"),
        ("people keep getting randomly booted back to the login screen every few mins", "INC-102"),
        ("customers say card payments just spin forever and fail at checkout", "INC-104"),
        ("that nightly csv python job keeps dying and restarting itself over and over", "INC-105"),
    ]

    table = Table(title="Day 10: Raw Query vs. Query Rewriting vs. HyDE (FAISS Top-1)", border_style="cyan")
    table.add_column("Vague User Query", style="bold white", width=34)
    table.add_column("Target", justify="center", style="cyan")
    table.add_column("Raw Query", justify="center")
    table.add_column("Rewritten", justify="center")
    table.add_column("HyDE (Doc-to-Doc)", justify="center")

    stats = {
        "raw": {"hits": 0, "scores": [], "times": [], "passed_guardrail": 0},
        "rewrite": {"hits": 0, "scores": [], "times": [], "passed_guardrail": 0},
        "hyde": {"hits": 0, "scores": [], "times": [], "passed_guardrail": 0},
    }
    demo_artifacts = None

    for i, (q, target) in enumerate(vague_suite):
        # 1. Baseline: Raw vague query
        t0 = time.perf_counter()
        r_id, r_score = search_faiss(q, index, sections)
        r_ms = (time.perf_counter() - t0) * 1000

        # 2. Query Rewriting
        t0 = time.perf_counter()
        rewritten = rewrite_query(q)
        w_id, w_score = search_faiss(rewritten, index, sections)
        w_ms = (time.perf_counter() - t0) * 1000

        # 3. HyDE (Hypothetical Document Embeddings)
        t0 = time.perf_counter()
        hyde_doc = generate_hyde_doc(q)
        h_id, h_score = search_faiss(hyde_doc, index, sections)
        h_ms = (time.perf_counter() - t0) * 1000

        if i == 0:
            demo_artifacts = (q, rewritten, hyde_doc, r_score, w_score, h_score)

        for key, pred, score, ms in [
            ("raw", r_id, r_score, r_ms),
            ("rewrite", w_id, w_score, w_ms),
            ("hyde", h_id, h_score, h_ms),
        ]:
            stats[key]["hits"] += int(pred == target)
            stats[key]["scores"].append(score)
            stats[key]["times"].append(ms)
            stats[key]["passed_guardrail"] += int(score >= MIN_SCORE)

        fmt = lambda pred, sc: f"[green]{pred} ({sc:.2f})[/green]" if pred == target else f"[red]{pred} ({sc:.2f})[/red]"
        table.add_row(q, target, fmt(r_id, r_score), fmt(w_id, w_score), fmt(h_id, h_score))

    # Print Deep-Dive Transformation Panel for Query #1
    q0, rw0, hy0, rs0, ws0, hs0 = demo_artifacts
    console.print(Panel(
        f"[bold red]1. Raw Vague Query[/bold red] (Cosine: {rs0:.3f}):\n   {q0}\n\n"
        f"[bold yellow]2. LLM Rewritten Query[/bold yellow] (Cosine: {ws0:.3f}):\n   {rw0}\n\n"
        f"[bold green]3. HyDE Hypothetical Runbook[/bold green] (Cosine: {hs0:.3f}):\n   "
        + hy0.replace("\n", "\n   "),
        title="Query Transformation Deep-Dive (Target: INC-101)",
        border_style="magenta",
    ))

    console.print(table)

    # Production Trade-off Scorecard
    n = len(vague_suite)
    score_table = Table(title="Production Trade-Off: Similarity Lift vs. Latency", border_style="green")
    score_table.add_column("Strategy", style="bold white")
    score_table.add_column("Top-1 Recall", justify="right", style="bold green")
    score_table.add_column("Avg Cosine", justify="right", style="cyan")
    score_table.add_column(f"Pass >={MIN_SCORE} Guardrail", justify="right", style="yellow")
    score_table.add_column("Avg Latency", justify="right", style="magenta")

    labels = [
        ("raw", "Baseline (Raw Query)"),
        ("rewrite", "Query Rewriting (LLM -> Search)"),
        ("hyde", "HyDE (LLM -> Fake Doc -> Search)"),
    ]
    for key, label in labels:
        s = stats[key]
        avg_sc = sum(s["scores"]) / n
        avg_ms = sum(s["times"]) / n
        score_table.add_row(
            label,
            f"{s['hits']}/{n} ({s['hits']/n*100:.0f}%)",
            f"{avg_sc:.3f}",
            f"{s['passed_guardrail']}/{n}",
            f"{avg_ms:.0f} ms",
        )

    console.print(score_table)