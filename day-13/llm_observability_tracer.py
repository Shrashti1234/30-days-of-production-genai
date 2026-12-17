import json
import os
import re
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional
import faiss
import tiktoken
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sentence_transformers import CrossEncoder, SentenceTransformer

console = Console()
RUNBOOK_PATH = Path("data/incident_runbook.md")
INDEX_PATH = Path("day-05/runbook.faiss")
TRACE_LOG_PATH = Path("day-13/traces.jsonl")
RERANK_MIN_LOGIT = -2.5

# Illustrative Flash-Lite tier token pricing ($ per 1M tokens) for local cost budgeting
INPUT_COST_PER_1M = 0.10
OUTPUT_COST_PER_1M = 0.40

if not os.getenv("GEMINI_API_KEY"):
    console.print("[bold red]Missing GEMINI_API_KEY![/bold red] Run: $env:GEMINI_API_KEY='your_key'")
    raise SystemExit(1)

client = genai.Client()
enc = tiktoken.get_encoding("o200k_base")


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: Optional[str]
    name: str
    start_ms: float
    duration_ms: float = 0.0
    status: str = "OK"
    attributes: dict[str, Any] = field(default_factory=dict)


class RAGTracer:
    """Lightweight OpenTelemetry-style tracer for nested RAG pipeline spans."""

    def __init__(self, trace_name: str):
        self.trace_id = f"tr_{uuid.uuid4().hex[:10]}"
        self.trace_name = trace_name
        self.spans: list[Span] = []
        self._stack: list[str] = []
        self._t0 = time.perf_counter()

    @contextmanager
    def span(self, name: str, **attrs):
        parent_id = self._stack[-1] if self._stack else None
        sp = Span(
            trace_id=self.trace_id,
            span_id=f"sp_{uuid.uuid4().hex[:8]}",
            parent_id=parent_id,
            name=name,
            start_ms=(time.perf_counter() - self._t0) * 1000,
            attributes=dict(attrs),
        )
        self.spans.append(sp)
        self._stack.append(sp.span_id)
        t_start = time.perf_counter()
        try:
            yield sp
        except Exception as exc:
            sp.status = "ERROR"
            sp.attributes["error"] = str(exc)
            raise
        finally:
            sp.duration_ms = (time.perf_counter() - t_start) * 1000
            self._stack.pop()

    def total_ms(self) -> float:
        return self.spans[0].duration_ms if self.spans else 0.0

    def export_jsonl(self, path: Path):
        record = {
            "trace_id": self.trace_id,
            "trace_name": self.trace_name,
            "total_ms": round(self.total_ms(), 2),
            "spans": [asdict(s) for s in self.spans],
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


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


def traced_rag_query(query: str, bm25, index, embedder, reranker, sections):
    tracer = RAGTracer(trace_name="rag_incident_triage")

    with tracer.span("rag_request", query=query) as root:
        # 1. Sparse BM25 Retrieval
        with tracer.span("stage1.bm25_search") as sp:
            b_scores = bm25.get_scores(tokenize_tech(query))
            b_hits = sorted([(i, float(s)) for i, s in enumerate(b_scores) if s > 0], key=lambda x: x[1], reverse=True)
            sp.attributes["matched_docs"] = len(b_hits)

        # 2. Dense FAISS Vector Retrieval
        with tracer.span("stage1.faiss_search", model="all-MiniLM-L6-v2") as sp:
            q_vec = embedder.encode([query], normalize_embeddings=True).astype("float32")
            v_scores, v_idxs = index.search(q_vec, k=len(sections))
            v_hits = [(int(i), float(s)) for i, s in zip(v_idxs[0], v_scores[0])]
            sp.attributes["top_cosine"] = round(v_hits[0][1], 4)

        # 3. Reciprocal Rank Fusion
        with tracer.span("stage1.rrf_fusion", k=60) as sp:
            rrf = {}
            for rank, (doc_idx, _) in enumerate(b_hits, start=1):
                rrf[doc_idx] = rrf.get(doc_idx, 0.0) + 1.0 / (60 + rank)
            for rank, (doc_idx, _) in enumerate(v_hits, start=1):
                rrf[doc_idx] = rrf.get(doc_idx, 0.0) + 1.0 / (60 + rank)
            candidates = [doc_idx for doc_idx, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)]
            sp.attributes["candidates"] = len(candidates)

        # 4. Cross-Encoder Reranking
        with tracer.span("stage2.cross_encoder_rerank", model="ms-marco-MiniLM-L-6-v2") as sp:
            pairs = [(query, sections[i]["text"]) for i in candidates]
            logits = reranker.predict(pairs)
            ranked = sorted(
                [(sections[i]["id"], float(logit), sections[i]) for i, logit in zip(candidates, logits)],
                key=lambda x: x[1],
                reverse=True,
            )
            top_id, top_logit, _ = ranked[0]
            sp.attributes["top_incident"] = top_id
            sp.attributes["top_logit"] = round(top_logit, 2)

        # 5. Pre-LLM Confidence Guardrail
        with tracer.span("stage3.guardrail_check", min_logit=RERANK_MIN_LOGIT) as sp:
            abstained = top_logit < RERANK_MIN_LOGIT
            sp.attributes["abstained"] = abstained
            if abstained:
                sp.status = "ABSTAINED"
                root.status = "ABSTAINED"
                root.attributes.update({"prompt_tokens": 0, "completion_tokens": 0, "est_cost_usd": 0.0})
                return (
                    f"ABSTAINED (top_logit={top_logit:.2f} < {RERANK_MIN_LOGIT}): Out-of-scope query blocked before LLM call.",
                    tracer,
                )

        # 6. Grounded LLM Generation
        with tracer.span("stage4.llm_generate", model="gemini-3.5-flash-lite") as sp:
            context = "\n\n".join(doc["text"] for _, _, doc in ranked[:2])
            prompt = (
                "You are an on-call SRE assistant. Answer ONLY using the runbook context below.\n"
                "Cite the incident ID (e.g., [INC-101]) and keep the answer under 2 concise sentences.\n\n"
                f"Context:\n{context}\n\nQuestion: {query}"
            )
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0),
            )
            answer = resp.text.strip()

            usage = getattr(resp, "usage_metadata", None)
            in_tok = getattr(usage, "prompt_token_count", None) or len(enc.encode(prompt))
            out_tok = getattr(usage, "candidates_token_count", None) or len(enc.encode(answer))
            cost_usd = (in_tok * INPUT_COST_PER_1M + out_tok * OUTPUT_COST_PER_1M) / 1_000_000

            sp.attributes.update({"prompt_tokens": in_tok, "completion_tokens": out_tok, "est_cost_usd": round(cost_usd, 6)})
            root.attributes.update({"prompt_tokens": in_tok, "completion_tokens": out_tok, "est_cost_usd": round(cost_usd, 6)})

    return answer, tracer


def render_waterfall(tracer: RAGTracer, title: str):
    """Render a LangSmith/Phoenix-style span waterfall timeline in the terminal."""
    total = max(tracer.total_ms(), 0.01)
    bar_width = 24

    tbl = Table(title=f"{title}  [dim](trace_id: {tracer.trace_id})[/dim]", border_style="cyan")
    tbl.add_column("Span Hierarchy", style="bold white", width=30)
    tbl.add_column("Waterfall Timeline", style="cyan", width=bar_width + 2)
    tbl.add_column("Latency", justify="right", style="yellow")
    tbl.add_column("% Total", justify="right", style="magenta")
    tbl.add_column("Key Attributes", style="dim", width=34)

    root_start = tracer.spans[0].start_ms
    for idx, sp in enumerate(tracer.spans):
        prefix = "" if idx == 0 else "├─ " if idx < len(tracer.spans) - 1 else "└─ "
        rel_start = max(0.0, (sp.start_ms - root_start) / total)
        rel_len = max(0.04, sp.duration_ms / total)
        start_col = min(bar_width - 1, int(rel_start * bar_width))
        fill_cols = max(1, min(bar_width - start_col, int(round(rel_len * bar_width))))
        color = "red" if sp.status == "ABSTAINED" else ("green" if "llm" in sp.name else "cyan")
        bar = "░" * start_col + f"[{color}]" + "█" * fill_cols + f"[/{color}]" + "░" * (bar_width - start_col - fill_cols)

        pct = (sp.duration_ms / total) * 100
        attr_str = ", ".join(f"{k}={v}" for k, v in sp.attributes.items() if k != "query")
        tbl.add_row(f"{prefix}{sp.name}", bar, f"{sp.duration_ms:.1f} ms", f"{pct:.1f}%", attr_str[:34])

    console.print(tbl)


if __name__ == "__main__":
    sections = load_sections(RUNBOOK_PATH)
    bm25 = BM25Okapi([tokenize_tech(s["text"]) for s in sections])
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index(str(INDEX_PATH))
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Warm-up local models so traces reflect steady-state production latency
    _ = embedder.encode(["warmup"], normalize_embeddings=True)
    _ = reranker.predict([("warmup", sections[0]["text"])])

    # Clear old trace file for a clean demo run
    if TRACE_LOG_PATH.exists():
        TRACE_LOG_PATH.unlink()

    # Trace 1: Valid In-Scope Hard Query (Full RAG Execution)
    q1 = "Checkout API failing from exhausted DB connections, not a payment timeout."
    ans1, tr1 = traced_rag_query(q1, bm25, index, embedder, reranker, sections)
    tr1.export_jsonl(TRACE_LOG_PATH)

    # Trace 2: Out-of-Scope Trap (Guardrail Short-Circuit)
    q2 = "How do I fix a MongoDB replica set election timeout error?"
    ans2, tr2 = traced_rag_query(q2, bm25, index, embedder, reranker, sections)
    tr2.export_jsonl(TRACE_LOG_PATH)

    render_waterfall(tr1, "Trace 1: Full RAG Execution (In-Scope Incident)")
    console.print(Panel(ans1, title="Trace 1 Grounded Output", border_style="green"))

    render_waterfall(tr2, "Trace 2: Guardrail Short-Circuit (Out-of-Scope Trap)")
    console.print(Panel(ans2, title="Trace 2 Guardrail Output", border_style="yellow"))

    # Latency & Cost Comparison Summary
    llm_span = next((s for s in tr1.spans if s.name == "stage4.llm_generate"), None)
    llm_share = (llm_span.duration_ms / tr1.total_ms() * 100) if llm_span else 0.0
    local_ms = tr1.total_ms() - (llm_span.duration_ms if llm_span else 0.0)
    speedup = tr1.total_ms() / max(tr2.total_ms(), 0.01)

    console.print(Panel.fit(
        f"[bold cyan]Observability Insights (Exported {len([tr1, tr2])} traces → {TRACE_LOG_PATH})[/bold cyan]\n"
        f"• [bold white]Bottleneck Proof (Trace 1):[/bold white] Local Retrieval+Rerank = [cyan]{local_ms:.1f} ms[/cyan] | "
        f"LLM Network Call = [green]{llm_span.duration_ms:.1f} ms ({llm_share:.1f}% of total latency)[/green]\n"
        f"• [bold white]Guardrail ROI (Trace 2):[/bold white] Short-circuiting saved [yellow]{speedup:.1f}x latency[/yellow] "
        f"({tr2.total_ms():.1f} ms vs {tr1.total_ms():.1f} ms) and [green]100% LLM token cost[/green].",
        border_style="magenta",
    ))
    