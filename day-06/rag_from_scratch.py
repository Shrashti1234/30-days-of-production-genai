import os
import time
from pathlib import Path
import faiss
import tiktoken
from google import genai
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sentence_transformers import SentenceTransformer

console = Console()
RUNBOOK_PATH = Path("data/incident_runbook.md")
INDEX_PATH = Path("day-05/runbook.faiss")
MIN_SCORE = 0.35  # Guardrail: skip LLM if retrieval confidence is too low

if not os.getenv("GEMINI_API_KEY"):
    console.print("[bold red]Missing GEMINI_API_KEY![/bold red] Run: $env:GEMINI_API_KEY='your_key'")
    raise SystemExit(1)

client = genai.Client()
embedder = SentenceTransformer("all-MiniLM-L6-v2")
enc = tiktoken.get_encoding("o200k_base")


def load_sections(path: Path):
    raw = path.read_text(encoding="utf-8").strip()
    sections = []
    for block in raw.split("\n## "):
        block = block.lstrip("# ").strip()
        lines = block.splitlines()
        sections.append({"title": lines[0], "content": "\n".join(lines[1:]).strip()})
    return sections


def retrieve(query: str, index, sections, top_k: int = 2):
    t0 = time.perf_counter()
    q_vec = embedder.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(q_vec, k=top_k)
    ms = (time.perf_counter() - t0) * 1000
    hits = [(float(s), sections[i]) for s, i in zip(scores[0], idxs[0])]
    return hits, ms


def generate_llm(prompt: str):
    t0 = time.perf_counter()
    resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    ms = (time.perf_counter() - t0) * 1000
    return resp.text.strip(), ms


def rag_pipeline(query: str, index, sections):
    hits, ret_ms = retrieve(query, index, sections, top_k=2)
    top_score = hits[0][0]

    # Guardrail: abstain before spending LLM tokens on irrelevant queries
    if top_score < MIN_SCORE:
        return (
            f"BLOCKED (Guardrail): Top retrieval score ({top_score:.2f}) < {MIN_SCORE}. "
            "No relevant runbook entry found — skipped LLM call to prevent hallucination.",
            {"ret_ms": ret_ms, "llm_ms": 0.0, "tokens": 0, "top_score": top_score, "status": "ABSTAINED"},
        )

    context = "\n\n".join(f"[{h['title']}]\n{h['content']}" for _, h in hits)
    prompt = (
        "You are an on-call SRE assistant. Answer ONLY using the runbook context below.\n"
        "Cite the incident ID (e.g., [INC-101]) and keep the answer under 3 concise sentences.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )
    prompt_tokens = len(enc.encode(prompt))
    answer, llm_ms = generate_llm(prompt)
    return answer, {
        "ret_ms": ret_ms,
        "llm_ms": llm_ms,
        "tokens": prompt_tokens,
        "top_score": top_score,
        "status": "GROUNDED",
    }


if __name__ == "__main__":
    sections = load_sections(RUNBOOK_PATH)
    index = faiss.read_index(str(INDEX_PATH))

    # Test 1: Real incident query — Raw LLM vs. Scratch RAG
    q1 = "API latency is spiking during peak traffic but CPU looks normal. What exact command should I run?"
    raw_ans, raw_ms = generate_llm(f"Answer concisely in 2 sentences: {q1}")
    rag_ans, rag_m = rag_pipeline(q1, index, sections)

    console.print(Panel(raw_ans, title=f"Raw LLM (No RAG) — {raw_ms:.0f} ms", border_style="red"))
    console.print(Panel(rag_ans, title="Day 6 Scratch RAG (FAISS + Gemini 3.5 Flash-Lite)", border_style="green"))

    # Test 2: Out-of-scope query — Guardrail Test
    q2 = "How do I reset my corporate Slack password?"
    guard_ans, guard_m = rag_pipeline(q2, index, sections)
    console.print(Panel(guard_ans, title=f"Out-of-Scope Test: '{q2}'", border_style="yellow"))

    # Telemetry Scorecard
    table = Table(title="Day 6 RAG Pipeline Telemetry", border_style="cyan")
    table.add_column("Test Case", style="bold white")
    table.add_column("Status", style="bold")
    table.add_column("Top Score", justify="right", style="yellow")
    table.add_column("Ret. ms", justify="right", style="cyan")
    table.add_column("LLM ms", justify="right", style="magenta")
    table.add_column("Prompt Tok", justify="right", style="green")

    table.add_row("Incident Query (RAG)", f"[green]{rag_m['status']}[/green]", f"{rag_m['top_score']:.3f}", f"{rag_m['ret_ms']:.1f}", f"{rag_m['llm_ms']:.0f}", str(rag_m["tokens"]))
    table.add_row("Out-of-Scope Query", f"[yellow]{guard_m['status']}[/yellow]", f"{guard_m['top_score']:.3f}", f"{guard_m['ret_ms']:.1f}", f"{guard_m['llm_ms']:.0f}", str(guard_m["tokens"]))
    console.print(table)