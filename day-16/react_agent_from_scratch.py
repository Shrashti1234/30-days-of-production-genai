import json
import os
import re
import time
from pathlib import Path
from typing import Literal
import faiss
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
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


# --- Reuse Week 2 Hybrid Search Retriever (BM25 + FAISS RRF) ---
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


# --- 1. Local Agent Tools ---
def list_firing_alerts() -> dict:
    """Discover which production services currently have active PagerDuty alerts."""
    return {
        "firing_alerts": [
            {
                "alert_id": "ALRT-884",
                "service": "auth",
                "severity": "CRITICAL",
                "summary": "Spike in HTTP 500 on /v1/auth/refresh; users randomly logged out",
                "requests_per_minute": 2800,
                "error_rate_pct": 6.4,
            }
        ],
        "healthy_services": ["checkout", "redis", "kafka"],
    }


def inspect_service_logs(service_name: str) -> dict:
    """Fetch recent error log lines for a given service."""
    logs = {
        "auth": {
            "service": "auth",
            "recent_errors": [
                "WARN auth-pod-2: NTP clock skew detected (+34.2s drift vs auth-pod-1)",
                "ERROR /v1/auth/refresh: JWT validation failed (iat/nbf claim in future) -> HTTP 500",
            ],
        },
        "checkout": {"service": "checkout", "recent_errors": ["INFO: All health checks passing"]},
    }
    key = service_name.strip().lower()
    if key in logs:
        return logs[key]
    return {"error": f"503 Telemetry API unavailable for service '{service_name}'. Service not found or unreachable."}


def search_incident_runbook(query: str) -> dict:
    """Hybrid Search (BM25 + FAISS RRF) over data/incident_runbook.md."""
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


def calculate_sla_impact(downtime_minutes: float, requests_per_minute: int, error_rate_pct: float) -> dict:
    """Deterministic Python math for failed requests & 99.9% monthly SLA budget burn."""
    downtime = float(downtime_minutes)
    rpm = int(requests_per_minute)
    err_pct = float(error_rate_pct)

    total_reqs = int(downtime * rpm)
    failed_reqs = int(round(total_reqs * (err_pct / 100.0)))
    effective_downtime = downtime * (err_pct / 100.0)
    budget_burned_pct = (effective_downtime / 43.2) * 100.0  # 43.2 mins = 0.1% of 30 days
    return {
        "total_requests": total_reqs,
        "failed_requests": failed_reqs,
        "effective_downtime_mins": round(effective_downtime, 2),
        "monthly_99_9_sla_budget_burned_pct": round(budget_burned_pct, 2),
    }


TOOL_REGISTRY = {
    "list_firing_alerts": list_firing_alerts,
    "inspect_service_logs": inspect_service_logs,
    "search_incident_runbook": search_incident_runbook,
    "calculate_sla_impact": calculate_sla_impact,
}


# --- 2. Pydantic-Enforced ReAct Schema (Eliminates Fragile Regex Parsing) ---
class ReActStep(BaseModel):
    thought: str = Field(..., description="Concise reasoning about current evidence and the exact next step")
    action: Literal[
        "list_firing_alerts",
        "inspect_service_logs",
        "search_incident_runbook",
        "calculate_sla_impact",
        "FINAL_ANSWER",
    ] = Field(..., description="Tool to invoke next, or FINAL_ANSWER when all required evidence is gathered")
    action_input_json: str = Field(
        default="{}",
        description='Valid JSON object string of arguments for the tool (e.g. \'{"service_name": "auth"}\'), or "{}" if none',
    )
    final_answer: str = Field(
        default="",
        description="Final synthesized answer with citations (populate ONLY when action is FINAL_ANSWER, else empty string)",
    )


REACT_SYSTEM_PROMPT = """You are an autonomous SRE Incident Triage Agent running a strict ReAct (Reason -> Act -> Observe) loop.

Available tools and exact JSON argument schemas:
1. list_firing_alerts | args: {} -> Lists active critical alerts with service name, rpm, and error_rate_pct.
2. inspect_service_logs | args: {"service_name": "<name>"} -> Fetches recent error logs for a service.
3. search_incident_runbook | args: {"query": "<symptom or error>"} -> Hybrid RAG search over incident_runbook.md.
4. calculate_sla_impact | args: {"downtime_minutes": <num>, "requests_per_minute": <int>, "error_rate_pct": <num>} -> Exact SLA burn math.
5. FINAL_ANSWER | args: {} -> Finish and populate final_answer once you have all evidence (or if a tool error prevents proceeding).

Rules:
- Take ONE step at a time. Never invent metrics, log lines, runbook steps, or math.
- Never repeat an identical tool call with the same arguments.
- If a tool returns a 503/unreachable error, do NOT fabricate an answer or loop endlessly—stop with FINAL_ANSWER explaining what failed.
"""


def call_react_llm(scratchpad: str) -> ReActStep:
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=scratchpad,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    system_instruction=REACT_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=ReActStep,
                ),
            )
            return ReActStep.model_validate_json(resp.text.strip())
        except Exception as exc:
            if attempt == 2:
                raise exc
            time.sleep(2.5 * (attempt + 1))


def run_react_agent(user_query: str, max_steps: int = 6):
    """Plain-Python ReAct Loop with Duplicate-Call Loop Detection & Max-Step Guardrail."""
    scratchpad = f"User Request: {user_query}\n\nBegin your step-by-step investigation.\n"
    trace = []
    seen_calls: set[tuple[str, str]] = set()
    guardrail_triggers = 0
    t_total = time.perf_counter()

    for step_num in range(1, max_steps + 1):
        t_step = time.perf_counter()
        decision = call_react_llm(scratchpad)

        if decision.action == "FINAL_ANSWER":
            step_ms = (time.perf_counter() - t_step) * 1000
            trace.append({
                "step": step_num,
                "thought": decision.thought,
                "action": "FINAL_ANSWER",
                "args": "{}",
                "obs": "Synthesized final response",
                "status": "DONE",
                "ms": step_ms,
            })
            total_ms = (time.perf_counter() - t_total) * 1000
            return decision.final_answer, trace, total_ms, guardrail_triggers

        # Parse JSON arguments safely (self-healing if LLM emits malformed JSON)
        try:
            parsed_args = json.loads(decision.action_input_json or "{}")
            if not isinstance(parsed_args, dict):
                raise ValueError("action_input_json must be a JSON object")
        except Exception as exc:
            guardrail_triggers += 1
            obs_text = f"GUARDRAIL_ERROR: Invalid JSON arguments ({exc}). Provide a valid JSON object."
            status = "PARSE_ERR"
        else:
            canonical_key = (decision.action, json.dumps(parsed_args, sort_keys=True))
            if canonical_key in seen_calls:
                guardrail_triggers += 1
                obs_text = (
                    f"GUARDRAIL_LOOP_BLOCKED: Duplicate call to {decision.action}({canonical_key[1]}). "
                    "Do NOT repeat calls—either choose a different tool or return FINAL_ANSWER."
                )
                status = "LOOP_BLOCKED"
            else:
                seen_calls.add(canonical_key)
                try:
                    result = TOOL_REGISTRY[decision.action](**parsed_args)
                    obs_text = json.dumps(result)
                    status = "TOOL_ERR" if "error" in result else "OK"
                except Exception as exc:
                    obs_text = json.dumps({"error": str(exc)})
                    status = "TOOL_ERR"

        step_ms = (time.perf_counter() - t_step) * 1000
        trace.append({
            "step": step_num,
            "thought": decision.thought,
            "action": decision.action,
            "args": decision.action_input_json,
            "obs": obs_text,
            "status": status,
            "ms": step_ms,
        })

        # Append Thought -> Action -> Observation back into the scratchpad
        scratchpad += (
            f"\nStep {step_num}:\n"
            f"Thought: {decision.thought}\n"
            f"Action: {decision.action}({decision.action_input_json})\n"
            f"Observation: {obs_text}\n"
        )
        time.sleep(1.2)

    guardrail_triggers += 1
    total_ms = (time.perf_counter() - t_total) * 1000
    return f"STOPPED BY GUARDRAIL: Reached max_steps={max_steps} without a final answer.", trace, total_ms, guardrail_triggers


def render_trace_table(title: str, trace: list[dict]):
    tbl = Table(title=title, border_style="cyan", show_lines=True)
    tbl.add_column("Step", justify="center", style="bold cyan", width=4)
    tbl.add_column("Thought (Reason)", style="yellow", width=34)
    tbl.add_column("Action (Act)", style="bold white", width=26)
    tbl.add_column("Observation Preview (Observe)", style="magenta", width=34)
    tbl.add_column("Status", justify="center", width=10)

    for row in trace:
        st = row["status"]
        badge = (
            f"[bold green]{st}[/bold green]"
            if st in {"OK", "DONE"}
            else f"[bold red]{st}[/bold red]"
        )
        action_str = f"{row['action']}\n[dim]{row['args']}[/dim]" if row["action"] != "FINAL_ANSWER" else "[green]FINAL_ANSWER[/green]"
        obs_preview = row["obs"][:95] + ("..." if len(row["obs"]) > 95 else "")
        tbl.add_row(str(row["step"]), row["thought"], action_str, obs_preview, badge)
    console.print(tbl)


if __name__ == "__main__":
    # Warm up local embedder for accurate latency timing
    _ = EMBEDDER.encode(["warmup"], normalize_embeddings=True)

    # Scenario 1: Autonomous Multi-Hop Triage (Agent must chain 4 dependent tools)
    q1 = (
        "Our pager just fired a critical alert, but I don't know which service is affected. "
        "Find the firing service, inspect its logs to confirm root cause, pull the exact runbook fix, "
        "and calculate failed requests plus 99.9% monthly SLA burn assuming a 15-minute incident."
    )
    ans1, tr1, ms1, g1 = run_react_agent(q1, max_steps=6)
    render_trace_table("Scenario 1: Autonomous Multi-Hop ReAct Investigation", tr1)
    console.print(Panel(ans1, title=f"Scenario 1 Final Triage Report ({len(tr1)} steps | {ms1:.0f} ms)", border_style="green"))

    # Scenario 2: Failure & Guardrail Handling (Unreachable 503 Service)
    q2 = "Inspect the live logs for the 'billing' service and tell me why it is crashing."
    ans2, tr2, ms2, g2 = run_react_agent(q2, max_steps=4)
    render_trace_table("Scenario 2: Unreachable Tool / Graceful Abstention Test", tr2)
    console.print(Panel(ans2, title=f"Scenario 2 Safe Termination ({len(tr2)} steps | {ms2:.0f} ms)", border_style="yellow"))

    # Summary Telemetry Table
    summary = Table(title="Day 16: Plain-Python ReAct Agent Scorecard", border_style="green")
    summary.add_column("Scenario", style="bold white")
    summary.add_column("ReAct Steps", justify="center", style="cyan")
    summary.add_column("Tools Invoked", justify="center", style="yellow")
    summary.add_column("Guardrail Interceptions", justify="center", style="magenta")
    summary.add_column("Total Latency", justify="right", style="green")

    summary.add_row("1. Multi-Hop Root-Cause Triage", str(len(tr1)), str(sum(1 for r in tr1 if r["action"] != "FINAL_ANSWER")), str(g1), f"{ms1:.0f} ms")
    summary.add_row("2. 503 Service Failure Recovery", str(len(tr2)), str(sum(1 for r in tr2 if r["action"] != "FINAL_ANSWER")), str(g2), f"{ms2:.0f} ms")
    console.print(summary)