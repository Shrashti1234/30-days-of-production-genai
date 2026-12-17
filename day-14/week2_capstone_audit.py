import json
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

GOLDEN_PATH = Path("data/golden_eval_dataset.json")
EVAL_REPORT_PATH = Path("day-12/eval_scorecard.json")
TRACE_LOG_PATH = Path("day-13/traces.jsonl")

WEEK2_FLOW = """
[bold cyan]User Query[/bold cyan] ──(Low Confidence?)──▶ [yellow]Day 10: Query Rewriting / HyDE Fallback[/yellow]
     │
     ▼
[bold blue]Day 8: Stage-1 Hybrid Search[/bold blue] (BM25 + FAISS merged via Reciprocal Rank Fusion)
     │
     ▼
[bold magenta]Day 9: Stage-2 Cross-Encoder Reranker[/bold magenta] (ms-marco-MiniLM-L-6-v2 Logits)
     │
     ├──[Logit < -2.5]──▶ [bold red]Abstain Immediately ($0 LLM tokens burned)[/bold red]
     ▼ [Logit >= -2.5]
[bold green]Gemini 3.5 Flash-Lite[/bold green] (Grounded Answer + Inline Citations)
     │
     ▼
[bold white]Days 11–13: 24-Case Golden Eval + Pydantic LLM-Judge + OpenTelemetry Span Tracer[/bold white]
"""


def run_capstone_audit():
    console.print(Panel(WEEK2_FLOW.strip(), title="Week 2 Production RAG Architecture (Days 8–14)", border_style="cyan"))

    # 1. Week 2 Module & Artifact Audit
    modules = [
        ("Day 8", "day-08/hybrid_search_rrf.py", "BM25 + FAISS Reciprocal Rank Fusion (fixes exact error codes)"),
        ("Day 9", "day-09/cross_encoder_reranker.py", "Local Cross-Encoder reranking + MRR / logit margin benchmark"),
        ("Day 10", "day-10/query_rewriting_hyde.py", "Query Rewriting & HyDE for vague 3 AM Slack queries"),
        ("Day 11", "day-11/build_golden_dataset.py", "Pydantic-validated 24-case stratified Golden Eval Dataset"),
        ("Day 12", "day-12/automated_rag_eval.py", "Automated 24-case retrieval lift + Pydantic LLM-as-a-Judge"),
        ("Day 13", "day-13/llm_observability_tracer.py", "OpenTelemetry-style nested span tracer & Gantt waterfall CLI"),
    ]

    mod_table = Table(title="Week 2 Engineering Stack & Artifact Audit", border_style="green")
    mod_table.add_column("Day", justify="center", style="bold cyan")
    mod_table.add_column("Module", style="bold white")
    mod_table.add_column("Production Capability", style="white")
    mod_table.add_column("Status", justify="center")

    for day, path, desc in modules:
        exists = Path(path).exists()
        badge = "[bold green]VERIFIED[/bold green]" if exists else "[bold red]MISSING[/bold red]"
        mod_table.add_row(day, path, desc, badge)

    console.print(mod_table)

    # 2. Load Quantitative Proof from Days 11, 12 & 13
    golden_count = len(json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))) if GOLDEN_PATH.exists() else 0

    if EVAL_REPORT_PATH.exists():
        report = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        v1 = report["week1_faiss"]
        v2 = report["week2_hybrid_rerank"]
        judge = report["llm_judge_summary"]

        score_tbl = Table(title=f"Week 1 vs. Week 2 Scorecard ({golden_count} Golden Eval Cases)", border_style="magenta")
        score_tbl.add_column("Production Metric", style="bold white")
        score_tbl.add_column("Week 1 (FAISS)", justify="right", style="yellow")
        score_tbl.add_column("Week 2 (Hybrid+Rerank)", justify="right", style="bold green")
        score_tbl.add_column("Lift", justify="right", style="cyan")

        metrics = [
            ("Context Recall@1 (In-Scope)", v1["recall_at_1"], v2["recall_at_1"]),
            ("Mean Reciprocal Rank (MRR)", v1["mrr"], v2["mrr"]),
            ("Out-of-Scope Abstention", v1["oos_abstention"], v2["oos_abstention"]),
            ("Overall 24-Case Pass Rate", v1["overall_pass"], v2["overall_pass"]),
        ]
        for label, a, b in metrics:
            delta = (b - a) * 100
            delta_str = f"[green]+{delta:.1f}%[/green]" if delta > 0 else f"[dim]{delta:.1f}%[/dim]"
            score_tbl.add_row(label, f"{a*100:.1f}%", f"{b*100:.1f}%", delta_str)

        score_tbl.add_section()
        score_tbl.add_row("LLM-Judge Faithfulness", "—", f"{judge['avg_faithfulness']:.2f} / 1.00", "[green]Verified[/green]")
        score_tbl.add_row("LLM-Judge Relevancy", "—", f"{judge['avg_relevancy']:.2f} / 1.00", "[green]Verified[/green]")
        score_tbl.add_row("Deterministic Fact Recall", "—", f"{judge['avg_fact_recall']*100:.0f}%", "[green]Verified[/green]")
        console.print(score_tbl)
    else:
        console.print("[yellow]Note: Run day-12/automated_rag_eval.py first to populate the live Week 1 vs Week 2 scorecard.[/yellow]")

    # 3. Parse Observability Traces from Day 13
    trace_line = "• Tracing log not found yet (run day-13/llm_observability_tracer.py)."
    if TRACE_LOG_PATH.exists():
        traces = [json.loads(line) for line in TRACE_LOG_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(traces) >= 2:
            t_full, t_abstain = traces[0]["total_ms"], traces[1]["total_ms"]
            speedup = t_full / max(t_abstain, 0.01)
            trace_line = (
                f"• [bold white]Day 13 Traces Verified ({len(traces)} logged):[/bold white] "
                f"Full RAG = [cyan]{t_full:.1f} ms[/cyan] | Guardrail Short-Circuit = [green]{t_abstain:.1f} ms ({speedup:.1f}x faster, $0 LLM cost)[/green]"
            )

    console.print(Panel.fit(
        f"[bold green]Week 2 Milestone Complete — Ready for Week 3: Production AI Agents![/bold green]\n"
        f"• Golden Dataset Cases: [cyan]{golden_count}[/cyan] | Architecture Diagram: [cyan]{Path('day-14/week2_architecture.png').exists()}[/cyan]\n"
        f"{trace_line}\n"
        "• [bold yellow]Week 3 Roadmap (Days 15–21):[/bold yellow] Function Calling → ReAct Loop from Scratch → Safe Tool Guardrails → MCP Server → Agent Memory & Evals.",
        border_style="yellow",
    ))


if __name__ == "__main__":
    run_capstone_audit()