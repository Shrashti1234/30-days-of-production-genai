import re
import time
from pathlib import Path
import faiss
from rank_bm25 import BM25Okapi
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sentence_transformers import CrossEncoder, SentenceTransformer

console = Console()
RUNBOOK_PATH = Path("data/incident_runbook.md")
INDEX_PATH = Path("day-05/runbook.faiss")


def load_sections(path: Path):
    raw = path.read_text(encoding="utf-8").strip()
    sections = []
    for block in raw.split("\n## "):
        block = block.lstrip("# ").strip()
        lines = block.splitlines()
        inc_id = lines[0].split(":")[0].strip()
        sections.append({"id": inc_id, "title": lines[0], "text": block})
    return sections


def tokenize_tech(text: str):
    return re.findall(r"[a-z0-9_-]+", text.lower())


def stage1_hybrid_rrf(query: str, bm25, index, embedder, sections, top_k: int = 6, k_rrf: int = 60):
    """Stage 1 (Fast Recall): BM25 + FAISS merged with Reciprocal Rank Fusion."""
    t0 = time.perf_counter()

    b_scores = bm25.get_scores(tokenize_tech(query))
    b_hits = sorted([(i, float(s)) for i, s in enumerate(b_scores) if s > 0], key=lambda x: x[1], reverse=True)

    q_vec = embedder.encode([query], normalize_embeddings=True).astype("float32")
    v_scores, v_idxs = index.search(q_vec, k=len(sections))
    v_hits = [(int(i), float(s)) for i, s in zip(v_idxs[0], v_scores[0])]

    rrf = {}
    for rank, (doc_idx, _) in enumerate(b_hits, start=1):
        rrf[doc_idx] = rrf.get(doc_idx, 0.0) + 1.0 / (k_rrf + rank)
    for rank, (doc_idx, _) in enumerate(v_hits, start=1):
        rrf[doc_idx] = rrf.get(doc_idx, 0.0) + 1.0 / (k_rrf + rank)

    ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]
    ms = (time.perf_counter() - t0) * 1000
    return ranked, ms


def stage2_rerank(query: str, candidates, sections, reranker: CrossEncoder):
    """Stage 2 (High Precision): Jointly score (query, doc) pairs with a Cross-Encoder."""
    t0 = time.perf_counter()
    pairs = [(query, sections[doc_idx]["text"]) for doc_idx, _ in candidates]
    logits = reranker.predict(pairs)
    reranked = sorted(
        [(doc_idx, float(logit)) for (doc_idx, _), logit in zip(candidates, logits)],
        key=lambda x: x[1],
        reverse=True,
    )
    ms = (time.perf_counter() - t0) * 1000
    return reranked, ms


def reciprocal_rank(ranked_list, sections, expected_id: str) -> float:
    for rank, (doc_idx, _) in enumerate(ranked_list, start=1):
        if sections[doc_idx]["id"] == expected_id:
            return 1.0 / rank
    return 0.0


if __name__ == "__main__":
    sections = load_sections(RUNBOOK_PATH)
    bm25 = BM25Okapi([tokenize_tech(s["text"]) for s in sections])
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index(str(INDEX_PATH))
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Warm-up pass (removes one-time cold-start latency, lesson from Day 5)
    _c, _ = stage1_hybrid_rrf("warmup", bm25, index, embedder, sections)
    _ = stage2_rerank("warmup", _c, sections, reranker)

    # Hard queries with overlapping service names, keyword traps & negation
    hard_queries = [
        ("Checkout API failing from exhausted DB connections, not a payment timeout", "INC-103", "Negation Trap"),
        ("Checkout gateway failing as payment webhook exceeds 10s, not Postgres", "INC-104", "Negation Trap"),
        ("Memory limit hit causing worker pods to crash, not Redis cache eviction", "INC-105", "Keyword Trap"),
        ("API latency spikes while CPU stays normal, not a Kafka lag issue", "INC-101", "Keyword Trap"),
        ("Analytics pipeline falling behind because downstream DB writes are slow", "INC-106", "Multi-Cause"),
    ]

    # 1. Deep-Dive: Before vs. After Reranking on Query #1
    demo_q, demo_target, _ = hard_queries[0]
    s1_demo, _ = stage1_hybrid_rrf(demo_q, bm25, index, embedder, sections)
    s2_demo, _ = stage2_rerank(demo_q, s1_demo, sections, reranker)

    s1_rank_map = {doc_idx: (rank, score) for rank, (doc_idx, score) in enumerate(s1_demo, 1)}

    diff_table = Table(
        title=f"Deep-Dive Reranking: '{demo_q}' (Target: {demo_target})",
        border_style="magenta",
    )
    diff_table.add_column("New Rank", justify="center", style="bold cyan")
    diff_table.add_column("Incident", style="bold white", width=34)
    diff_table.add_column("Stage 1 (RRF)", justify="center")
    diff_table.add_column("Cross-Encoder Logit", justify="right")
    diff_table.add_column("Rank Shift", justify="center")

    for new_rank, (doc_idx, logit) in enumerate(s2_demo, 1):
        old_rank, rrf_score = s1_rank_map[doc_idx]
        delta = old_rank - new_rank
        shift = f"[green]↑ +{delta}[/green]" if delta > 0 else (f"[red]↓ {delta}[/red]" if delta < 0 else "[dim]—[/dim]")
        logit_str = f"[green]{logit:+.2f}[/green]" if logit > 0 else f"[red]{logit:+.2f}[/red]"
        inc = sections[doc_idx]["title"]
        diff_table.add_row(f"#{new_rank}", inc, f"#{old_rank} ({rrf_score:.4f})", logit_str, shift)

    console.print(diff_table)

    # 2. Full 5-Query Hard Suite Shootout
    bench_table = Table(title="Day 9 Hard-Query Shootout: Hybrid RRF vs. Cross-Encoder Reranker", border_style="cyan")
    bench_table.add_column("Hard Query", style="bold white", width=44)
    bench_table.add_column("Trap Type", style="dim", width=13)
    bench_table.add_column("Expected", justify="center", style="cyan")
    bench_table.add_column("Stage 1: RRF", justify="center")
    bench_table.add_column("Stage 2: Rerank", justify="center")
    bench_table.add_column("Top Logit", justify="right", style="yellow")

    s1_hits = s2_hits = 0
    s1_mrr = s2_mrr = 0.0
    s1_times, s2_times = [], []

    for query, expected, trap in hard_queries:
        s1_res, t1 = stage1_hybrid_rrf(query, bm25, index, embedder, sections)
        s2_res, t2 = stage2_rerank(query, s1_res, sections, reranker)

        s1_times.append(t1)
        s2_times.append(t2)

        s1_top = sections[s1_res[0][0]]["id"]
        s2_top = sections[s2_res[0][0]]["id"]
        top_logit = s2_res[0][1]

        s1_hits += int(s1_top == expected)
        s2_hits += int(s2_top == expected)
        s1_mrr += reciprocal_rank(s1_res, sections, expected)
        s2_mrr += reciprocal_rank(s2_res, sections, expected)

        fmt = lambda pred: f"[green]{pred} ✓[/green]" if pred == expected else f"[red]{pred} ✗[/red]"
        bench_table.add_row(query, trap, expected, fmt(s1_top), fmt(s2_top), f"{top_logit:+.2f}")

    console.print(bench_table)

    # 3. Precision vs. Latency Trade-off Scorecard
    n = len(hard_queries)
    avg_s1 = sum(s1_times) / n
    avg_s2 = sum(s2_times) / n

    summary = Table(title="Production Trade-Off: Precision vs. Latency (Avg of 5 Queries)", border_style="green")
    summary.add_column("Retrieval Stage", style="bold white")
    summary.add_column("Top-1 Accuracy", justify="right", style="bold green")
    summary.add_column("MRR", justify="right", style="cyan")
    summary.add_column("Avg Latency", justify="right", style="yellow")

    summary.add_row("Stage 1: Hybrid Search (BM25 + FAISS RRF)", f"{s1_hits}/{n} ({s1_hits/n*100:.0f}%)", f"{s1_mrr/n:.3f}", f"{avg_s1:.1f} ms")
    summary.add_row("Stage 2: + Cross-Encoder Reranker", f"{s2_hits}/{n} ({s2_hits/n*100:.0f}%)", f"{s2_mrr/n:.3f}", f"{avg_s1 + avg_s2:.1f} ms (+{avg_s2:.1f} ms)")
    console.print(summary)

    # Signal-to-Noise Separation Callout
    rrf_gap = s1_demo[0][1] - s1_demo[1][1]
    ce_gap = s2_demo[0][1] - s2_demo[1][1]
    console.print(Panel.fit(
        "[bold yellow]Why Rerankers Crush Context Noise (Query #1 Top-1 vs Top-2 Margin):[/bold yellow]\n"
        f"• Stage 1 RRF Gap: [red]{rrf_gap:.4f}[/red] (scores look nearly tied — hard to threshold)\n"
        f"• Stage 2 Cross-Encoder Gap: [bold green]{ce_gap:.2f} logits[/bold green] (crystal-clear signal vs. noise separation)",
        border_style="yellow",
    ))