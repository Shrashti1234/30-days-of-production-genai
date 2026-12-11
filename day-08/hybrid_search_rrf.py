import re
from pathlib import Path
import faiss
from rank_bm25 import BM25Okapi
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sentence_transformers import SentenceTransformer

console = Console()
RUNBOOK_PATH = Path("data/incident_runbook.md")
INDEX_PATH = Path("day-05/runbook.faiss")


def load_sections(path: Path):
    raw = path.read_text(encoding="utf-8").strip()
    sections = []
    for block in raw.split("\n## "):
        block = block.lstrip("# ").strip()
        lines = block.splitlines()
        inc_id = lines[0].split(":")[0].strip()  # e.g., INC-103
        sections.append({"id": inc_id, "title": lines[0], "text": block})
    return sections


def tokenize_tech(text: str):
    """Preserve technical error codes like PG-53300 and ERR_502_UPSTREAM."""
    return re.findall(r"[a-z0-9_-]+", text.lower())


def bm25_search(query: str, bm25: BM25Okapi):
    scores = bm25.get_scores(tokenize_tech(query))
    # Only keep docs with an actual keyword hit (score > 0)
    ranked = [(idx, float(s)) for idx, s in enumerate(scores) if s > 0]
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def vector_search(query: str, index, embedder, k: int):
    q_vec = embedder.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(q_vec, k=k)
    return [(int(i), float(s)) for i, s in zip(idxs[0], scores[0])]


def reciprocal_rank_fusion(bm25_hits, vec_hits, k: int = 60):
    """Fuse sparse (BM25) + dense (FAISS) rankings without score-scale mismatch."""
    rrf_scores = {}
    for rank, (doc_idx, _) in enumerate(bm25_hits, start=1):
        rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
    for rank, (doc_idx, _) in enumerate(vec_hits, start=1):
        rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


if __name__ == "__main__":
    sections = load_sections(RUNBOOK_PATH)
    bm25 = BM25Okapi([tokenize_tech(s["text"]) for s in sections])
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index(str(INDEX_PATH))

    # Realistic evaluation set: paraphrased symptoms + exact error codes
    test_suite = [
        ("Why are customers getting booted from their accounts?", "INC-102", "Semantic"),
        ("Our analytics dashboard is falling way behind live data", "INC-106", "Semantic"),
        ("API feels super sluggish during traffic bursts", "INC-101", "Semantic"),
        ("PG-53300", "INC-103", "Exact Code"),
        ("ERR_504_TIMEOUT", "INC-104", "Exact Code"),
        ("container died with exit code 137", "INC-105", "Mixed"),
    ]

    table = Table(title="Day 8: BM25 vs. FAISS vs. Hybrid Search (RRF)", border_style="cyan")
    table.add_column("Query", style="bold white", width=38)
    table.add_column("Type", style="dim", width=10)
    table.add_column("Expected", justify="center", style="cyan")
    table.add_column("BM25 Only", justify="center")
    table.add_column("FAISS Only", justify="center")
    table.add_column("Hybrid (RRF)", justify="center")

    hits = {"bm25": 0, "faiss": 0, "hybrid": 0}

    for query, expected, q_type in test_suite:
        b_res = bm25_search(query, bm25)
        v_res = vector_search(query, index, embedder, k=len(sections))
        h_res = reciprocal_rank_fusion(b_res, v_res)

        b_top = sections[b_res[0][0]]["id"] if b_res else "NONE"
        v_top = sections[v_res[0][0]]["id"]
        h_top = sections[h_res[0][0]]["id"]

        hits["bm25"] += int(b_top == expected)
        hits["faiss"] += int(v_top == expected)
        hits["hybrid"] += int(h_top == expected)

        fmt = lambda pred: f"[green]{pred} ✓[/green]" if pred == expected else f"[red]{pred} ✗[/red]"
        table.add_row(query, q_type, expected, fmt(b_top), fmt(v_top), fmt(h_top))

    console.print(table)

    # Scorecard Summary
    n = len(test_suite)
    score_table = Table(title="Top-1 Retrieval Accuracy Benchmark", border_style="green")
    score_table.add_column("Retriever", style="bold white")
    score_table.add_column("Correct", justify="right", style="cyan")
    score_table.add_column("Top-1 Recall", justify="right", style="bold green")
    score_table.add_row("BM25 Only (Keyword)", f"{hits['bm25']}/{n}", f"{hits['bm25']/n*100:.1f}%")
    score_table.add_row("FAISS Only (Dense Vector)", f"{hits['faiss']}/{n}", f"{hits['faiss']/n*100:.1f}%")
    score_table.add_row("Hybrid Search (BM25 + FAISS via RRF)", f"{hits['hybrid']}/{n}", f"{hits['hybrid']/n*100:.1f}%")
    console.print(score_table)

    # Show exact RRF breakdown on the Day 5 failure case (PG-53300)
    b_demo = bm25_search("PG-53300", bm25)
    v_demo = vector_search("PG-53300", index, embedder, k=len(sections))
    h_demo = reciprocal_rank_fusion(b_demo, v_demo)
    b_rank = next((r for r, (i, _) in enumerate(b_demo, 1) if sections[i]["id"] == "INC-103"), "—")
    v_rank = next((r for r, (i, _) in enumerate(v_demo, 1) if sections[i]["id"] == "INC-103"), "—")
    h_rank = next((r for r, (i, _) in enumerate(h_demo, 1) if sections[i]["id"] == "INC-103"), "—")

    console.print(Panel.fit(
        f"[bold yellow]RRF Rescue Case — Query: 'PG-53300' (Target: INC-103)[/bold yellow]\n"
        f"• BM25 Rank: [green]#{b_rank}[/green]   |   FAISS Rank: [red]#{v_rank}[/red]   |   "
        f"[bold cyan]Hybrid RRF Rank: #{h_rank}[/bold cyan] (score: {h_demo[0][1]:.4f})",
        border_style="yellow",
    ))