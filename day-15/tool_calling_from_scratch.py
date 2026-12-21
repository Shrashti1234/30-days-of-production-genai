import json
import os
import re
import time
from pathlib import Path
import faiss
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sentence_transformers import SentenceTransformer

console = Console()
RUNBOOK_PATH = Path("data/incident_runbook.md")
INDEX_PATH = Path("day-05/runbook.faiss")

if not os.getenv("GEMINI_API_KEY"):
    console.print("[bold red]Missing GEMINI_API_KEY![/bold red] Run: $env:GEMINI_API_KEY='your_key'")
    raise SystemExit(1)

client = genai.Client()


# --- Load Your Week 2 Hybrid Retriever (BM25 + FAISS RRF) ---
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


SECTIONS = load_sections(RUNBOOK_PATH)
BM25 = BM25Okapi([tokenize_tech(s["text"]) for s in SECTIONS])
EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
FAISS_INDEX = faiss.read_index(str(INDEX_PATH))


# --- 1. Local Python Tool Implementations ---
def search_incident_runbook(query: str) -> dict:
    """Tool 1: Reuse Day 8 Hybrid Search (BM25 + FAISS RRF) as an Agent Tool."""
    b_scores = BM25.get_scores(tokenize_tech(query))
    b_hits = sorted([(i, float(s)) for i, s in enumerate(b_scores) if s > 0], key=lambda x: x[1], reverse=True)

    q_vec = EMBEDDER.encode([query], normalize_embeddings=True).astype("float32")
    v_scores, v_idxs = FAISS_INDEX.search(q_vec, k=len(SECTIONS))
    v_hits = [(int(i), float(s)) for i, s in zip(v_idxs[0], v_scores[0])]

    rrf = {}
    for rank, (doc_idx, _) in enumerate(b_hits, start=1):
        rrf[doc_idx] = rrf.get(doc_idx, 0.0) + 1.0 / (60 + rank)
    for rank, (doc_idx, _) in enumerate(v_hits, start=1):
        rrf[doc_idx] = rrf.get(doc_idx, 0.0) + 1.0 / (60 + rank)

    best_idx, best_score = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[0]
    hit = SECTIONS[best_idx]
    return {"incident_id": hit["id"], "rrf_score": round(best_score, 4), "runbook_entry": hit["text"]}


def check_service_metrics(service_name: str) -> dict:
    """Tool 2: Simulated live Prometheus/Datadog service telemetry lookup."""
    snapshot = {
        "checkout": {"status": "DEGRADED", "p99_ms": 2140, "error_rate_pct": 12.5, "pgbouncer_pool_used": "99% (198/200)"},
        "redis": {"status": "WARNING", "p99_ms": 860, "evictions_per_sec": 420, "memory_used": "98%"},
        "auth": {"status": "DEGRADED", "http_500_rate_pct": 6.4, "ntp_drift_ms": 34200},
        "kafka": {"status": "WARNING", "consumer_lag_mins": 17, "active_consumers": 8, "partitions": 6},
    }
    key = service_name.strip().lower()
    if key in snapshot:
        return {"service": key, **snapshot[key]}
    return {"service": key, "error": f"Unknown service '{service_name}'. Available: {list(snapshot.keys())}"}


def calculate_sla_impact(downtime_minutes: float, requests_per_minute: int, error_rate_pct: float) -> dict:
    """Tool 3: Deterministic Python math for outage & 99.9% monthly SLA budget burn."""
    downtime = float(downtime_minutes)
    rpm = int(requests_per_minute)
    err_pct = float(error_rate_pct)

    total_reqs = int(downtime * rpm)
    failed_reqs = int(round(total_reqs * (err_pct / 100.0)))
    monthly_999_budget_mins = 43.2  # 0.1% of 30-day month (43,200 mins)
    effective_downtime = downtime * (err_pct / 100.0)
    budget_burned_pct = (effective_downtime / monthly_999_budget_mins) * 100.0

    return {
        "total_requests": total_reqs,
        "failed_requests": failed_reqs,
        "effective_downtime_mins": round(effective_downtime, 2),
        "monthly_99_9_sla_budget_burned_pct": round(budget_burned_pct, 2),
    }


# Strict allowlist registry (prevents arbitrary execution if LLM hallucinates a tool name)
TOOL_REGISTRY = {
    "search_incident_runbook": search_incident_runbook,
    "check_service_metrics": check_service_metrics,
    "calculate_sla_impact": calculate_sla_impact,
}


# --- 2. Explicit JSON Tool Declarations Sent to the LLM ---
TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_incident_runbook",
            description="Search the production SRE incident runbook by error code (e.g., PG-53300) or symptom.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING, description="Error code or symptom to look up"),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="check_service_metrics",
            description="Fetch live production health metrics for a backend service (checkout, redis, auth, kafka).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "service_name": types.Schema(type=types.Type.STRING, description="Service name, e.g. checkout"),
                },
                required=["service_name"],
            ),
        ),
        types.FunctionDeclaration(
            name="calculate_sla_impact",
            description="Compute exact failed requests and 99.9% monthly SLA error-budget burn for an outage.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "downtime_minutes": types.Schema(type=types.Type.NUMBER, description="Incident duration in minutes"),
                    "requests_per_minute": types.Schema(type=types.Type.INTEGER, description="Traffic volume per minute"),
                    "error_rate_pct": types.Schema(type=types.Type.NUMBER, description="Error percentage (e.g., 12.5)"),
                },
                required=["downtime_minutes", "requests_per_minute", "error_rate_pct"],
            ),
        ),
    ]
)

SYSTEM_PROMPT = (
    "You are a production SRE assistant with access to local tools. "
    "Use tools whenever you need live service telemetry, incident runbook procedures, or exact SLA math. "
    "Do NOT call tools for general conceptual definitions you already know. "
    "Keep final answers concise (2–3 sentences) and cite incident IDs or exact metrics returned by tools."
)


def call_llm(contents):
    for attempt in range(3):
        try:
            return client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    system_instruction=SYSTEM_PROMPT,
                    tools=[TOOLS],
                ),
            )
        except Exception as exc:
            if attempt == 2:
                raise exc
            time.sleep(2.5 * (attempt + 1))


def run_tool_calling_turn(user_query: str, max_hops: int = 2):
    """Manual tool-calling loop: LLM -> Parse FunctionCall -> Dispatch -> Return Tool Result -> LLM."""
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=user_query)])]
    trace_log = []
    t_total = time.perf_counter()

    for hop in range(1, max_hops + 2):
        resp = call_llm(contents)

        if not resp.function_calls:
            total_ms = (time.perf_counter() - t_total) * 1000
            return resp.text.strip(), trace_log, total_ms

        # Preserve model's exact tool-call turn in conversation history
        contents.append(resp.candidates[0].content)
        tool_response_parts = []

        for fc in resp.function_calls:
            fn_name = fc.name
            fn_args = dict(fc.args) if fc.args else {}
            t0 = time.perf_counter()

            if fn_name not in TOOL_REGISTRY:
                result = {"error": f"Blocked unknown tool '{fn_name}'"}
                status = "BLOCKED"
            else:
                try:
                    result = TOOL_REGISTRY[fn_name](**fn_args)
                    status = "OK"
                except Exception as exc:
                    result = {"error": str(exc)}
                    status = "ERROR"

            tool_ms = (time.perf_counter() - t0) * 1000
            trace_log.append({
                "hop": hop,
                "tool": fn_name,
                "args": json.dumps(fn_args),
                "ms": tool_ms,
                "status": status,
                "preview": json.dumps(result)[:58] + "...",
            })
            tool_response_parts.append(
                types.Part.from_function_response(name=fn_name, response={"result": result})
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

    total_ms = (time.perf_counter() - t_total) * 1000
    return "Stopped: exceeded max tool-calling hops.", trace_log, total_ms


if __name__ == "__main__":
    # Warm-up local embedder so tool latency is accurate
    _ = EMBEDDER.encode(["warmup"], normalize_embeddings=True)

    test_cases = [
        (
            "Test 1: Multi-Tool Triage (Metrics + RAG Tool)",
            "We are seeing PG-53300 errors on checkout right now. Check live checkout metrics and give me the exact runbook fix.",
        ),
        (
            "Test 2: Deterministic Math Offloading",
            "Checkout has been degraded for 18 minutes at 4200 requests/min with a 12.5% error rate. Calculate exact failed requests and monthly 99.9% SLA burn.",
        ),
        (
            "Test 3: Zero-Tool Control (No Unnecessary Calls)",
            "In one sentence, what does Reciprocal Rank Fusion (RRF) do in hybrid search?",
        ),
    ]

    summary = Table(title="Day 15: Function Calling from Scratch — Execution Summary", border_style="green")
    summary.add_column("Scenario", style="bold white", width=36)
    summary.add_column("Tools Called", style="cyan", width=34)
    summary.add_column("Tool Calls", justify="center", style="yellow")
    summary.add_column("End-to-End", justify="right", style="magenta")

    for title, query in test_cases:
        answer, trace, total_ms = run_tool_calling_turn(query)

        if trace:
            trace_tbl = Table(title=f"Tool Call Trace — {title}", border_style="cyan")
            trace_tbl.add_column("Hop", justify="center", style="dim")
            trace_tbl.add_column("Tool Name", style="bold cyan")
            trace_tbl.add_column("LLM-Generated JSON Args", style="yellow", width=36)
            trace_tbl.add_column("Latency", justify="right", style="magenta")
            trace_tbl.add_column("Status", justify="center", style="bold green")
            for row in trace:
                trace_tbl.add_row(str(row["hop"]), row["tool"], row["args"], f"{row['ms']:.1f} ms", row["status"])
            console.print(trace_tbl)

        border = "green" if trace else "blue"
        console.print(Panel(answer, title=f"{title} — Final Synthesized Answer ({total_ms:.0f} ms)", border_style=border))

        tools_used = ", ".join(r["tool"] for r in trace) if trace else "[dim]None (answered directly)[/dim]"
        summary.add_row(title, tools_used, str(len(trace)), f"{total_ms:.0f} ms")
        time.sleep(1.5)

    console.print(summary)