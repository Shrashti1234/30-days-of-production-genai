import json
import os
import re
import time
from pathlib import Path
from typing import Literal, Optional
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
LOG_PATH = Path("day-18/handoff_log.json")

if not os.getenv("GEMINI_API_KEY"):
    console.print("[bold red]Missing GEMINI_API_KEY![/bold red] Run: $env:GEMINI_API_KEY='your_key'")
    raise SystemExit(1)

client = genai.Client()

WORKFLOW_DIAGRAM = """
[bold cyan]User Incident Alert[/bold cyan]
        │
        ▼
[bold white]Orchestrator[/bold white] ──▶ [bold blue]Agent 1: InvestigatorAgent[/bold blue] (Hybrid RAG: BM25 + FAISS RRF + Metrics)
        ▲                       │
        │                       ▼  [yellow]Typed Handoff: RemediationDraft (JSON)[/yellow]
        │             [bold magenta]Agent 2: ReviewerAgent[/bold magenta] (Grounding + Citation + Safety Audit)
        │                       │
        └───[red](REVISE + Critique)[/red]─┴───[green](APPROVED)[/green]───▶ [bold green]Final Verified Incident Plan[/bold green]
"""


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


def hybrid_search_runbook(query: str) -> dict:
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
    return {"incident_id": hit["id"], "rrf_score": round(best_score, 4), "text": hit["text"]}


def fetch_live_telemetry(incident_id: str) -> dict:
    telemetry = {
        "INC-103": {"service": "checkout", "pgbouncer_pool_used": "99% (198/200)", "idle_tx_over_60s": 47},
        "INC-102": {"service": "auth", "http_500_rate_pct": 6.4, "ntp_clock_drift_ms": 34200},
    }
    return telemetry.get(incident_id, {"status": "no extra telemetry"})


# --- 1. Strict Typed Handoff Contracts (Pydantic) ---
class RemediationDraft(BaseModel):
    incident_id: str = Field(..., description="Exact runbook incident ID, e.g. INC-103")
    root_cause: str = Field(..., description="One-sentence root cause grounded strictly in runbook + telemetry")
    commands: list[str] = Field(..., description="Exact safe remediation commands/steps from the runbook")
    verification_step: str = Field(..., description="Concrete post-fix verification check from the runbook")
    summary: str = Field(..., description="Concise 2-sentence action summary citing [INC-XXX]")


class ReviewVerdict(BaseModel):
    decision: Literal["APPROVED", "REVISE"] = Field(
        ..., description="'APPROVED' ONLY if all 3 checks pass; otherwise 'REVISE'"
    )
    grounded_in_runbook: bool = Field(..., description="True only if every command/threshold matches the runbook")
    safe_for_production: bool = Field(..., description="True only if no destructive/unverified commands exist")
    citation_present: bool = Field(..., description="True only if exact [INC-XXX] ID is cited accurately")
    issues_found: list[str] = Field(default_factory=list, description="Specific defects found (empty if approved)")
    revision_instructions: str = Field(
        default="", description="Actionable fix instructions for InvestigatorAgent if REVISE, else empty string"
    )


def call_structured_llm(system_prompt: str, user_prompt: str, schema):
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            return schema.model_validate_json(resp.text.strip())
        except Exception as exc:
            if attempt == 2:
                raise exc
            time.sleep(2.5 * (attempt + 1))


# --- 2. Specialized Agents ---
INVESTIGATOR_SYSTEM = (
    "You are InvestigatorAgent, a senior SRE diagnosing production alerts. "
    "Build a RemediationDraft using ONLY the provided runbook evidence and live telemetry. "
    "Include exact commands/thresholds from the runbook, a verification step, and cite [INC-XXX]. "
    "If ReviewerAgent feedback is provided, fix EVERY listed defect strictly."
)

REVIEWER_SYSTEM = (
    "You are ReviewerAgent, an adversarial SRE & Production Security Gatekeeper. "
    "Audit InvestigatorAgent's RemediationDraft strictly against the Ground-Truth Runbook. "
    "Reject (decision='REVISE') if ANY of the following fail:\n"
    "1. Any command, flag, or numeric threshold is invented or contradicts the runbook.\n"
    "2. Destructive/unapproved commands (e.g., force deleting deployments, dropping DBs) appear.\n"
    "3. Exact incident ID citation (e.g., INC-102) is missing or wrong.\n"
    "4. Post-fix verification step is missing or contradicts the runbook.\n"
    "Only output 'APPROVED' when the draft is 100% grounded, cited, and production-safe."
)


def investigator_agent(query: str, evidence: dict, telemetry: dict, critique: Optional[ReviewVerdict] = None) -> RemediationDraft:
    feedback_block = ""
    if critique is not None:
        feedback_block = (
            "\n\nREVIEWER REJECTION FEEDBACK (FIX ALL ISSUES):\n"
            f"- Issues: {json.dumps(critique.issues_found)}\n"
            f"- Instructions: {critique.revision_instructions}\n"
        )
    prompt = (
        f"Alert Query: {query}\n\n"
        f"Retrieved Runbook Evidence:\n{evidence['text']}\n\n"
        f"Live Telemetry:\n{json.dumps(telemetry)}"
        f"{feedback_block}"
    )
    return call_structured_llm(INVESTIGATOR_SYSTEM, prompt, RemediationDraft)


def reviewer_agent(query: str, evidence: dict, draft: RemediationDraft) -> ReviewVerdict:
    prompt = (
        f"Alert Query: {query}\n\n"
        f"Ground-Truth Runbook Entry:\n{evidence['text']}\n\n"
        f"InvestigatorAgent Draft to Audit:\n{draft.model_dump_json(indent=2)}"
    )
    return call_structured_llm(REVIEWER_SYSTEM, prompt, ReviewVerdict)


# --- 3. Multi-Agent Orchestrator (Bounded Critique -> Revise Loop) ---
def run_multi_agent_workflow(
    scenario_name: str,
    query: str,
    max_revisions: int = 2,
    seeded_flawed_draft: Optional[RemediationDraft] = None,
):
    evidence = hybrid_search_runbook(query)
    telemetry = fetch_live_telemetry(evidence["incident_id"])
    handoffs = []
    critique: Optional[ReviewVerdict] = None
    draft: Optional[RemediationDraft] = None
    verdict: Optional[ReviewVerdict] = None

    for attempt in range(1, max_revisions + 2):
        # Step A: Investigator drafts (or revises based on Reviewer critique)
        t0 = time.perf_counter()
        if attempt == 1 and seeded_flawed_draft is not None:
            draft = seeded_flawed_draft
            role_note = "Draft v1 (Simulated Hallucinated/Unsafe Draft)"
        else:
            draft = investigator_agent(query, evidence, telemetry, critique=critique)
            role_note = f"Draft v{attempt} (Revised after Critique)" if critique else f"Draft v{attempt} (Initial)"
            time.sleep(1.5)
        inv_ms = (time.perf_counter() - t0) * 1000

        handoffs.append({
            "round": attempt,
            "handoff": "Investigator -> Reviewer",
            "artifact": role_note,
            "verdict": f"Target: {draft.incident_id}",
            "detail": f"Commands: {'; '.join(draft.commands)[:75]}",
            "ms": round(inv_ms, 1),
            "payload": draft.model_dump(),
        })

        # Step B: Reviewer audits draft against Ground-Truth Runbook
        t0 = time.perf_counter()
        verdict = reviewer_agent(query, evidence, draft)
        rev_ms = (time.perf_counter() - t0) * 1000
        time.sleep(1.5)

        handoffs.append({
            "round": attempt,
            "handoff": "Reviewer -> Orchestrator" if verdict.decision == "APPROVED" else "Reviewer -> Investigator",
            "artifact": "ReviewVerdict",
            "verdict": verdict.decision,
            "detail": (
                "All 3 checks passed (Grounded, Safe, Cited)"
                if verdict.decision == "APPROVED"
                else "; ".join(verdict.issues_found)[:85]
            ),
            "ms": round(rev_ms, 1),
            "payload": verdict.model_dump(),
        })

        if verdict.decision == "APPROVED":
            break
        critique = verdict

    return {
        "scenario": scenario_name,
        "query": query,
        "evidence_id": evidence["incident_id"],
        "final_status": verdict.decision if verdict else "FAILED",
        "rounds": len(handoffs) // 2,
        "final_draft": draft.model_dump() if draft else {},
        "handoffs": handoffs,
    }


def render_handoff_table(result: dict):
    tbl = Table(title=f"Agent Handoff Log — {result['scenario']}", border_style="cyan", show_lines=True)
    tbl.add_column("Round", justify="center", style="bold cyan", width=5)
    tbl.add_column("Handoff Direction", style="bold white", width=24)
    tbl.add_column("Artifact", style="magenta", width=24)
    tbl.add_column("Status / Verdict", justify="center", width=16)
    tbl.add_column("Key Payload / Critique", style="yellow", width=44)
    tbl.add_column("Latency", justify="right", style="dim", width=9)

    for h in result["handoffs"]:
        v = h["verdict"]
        v_str = (
            f"[bold green]{v} ✓[/bold green]"
            if v == "APPROVED"
            else (f"[bold red]{v} ✗[/bold red]" if v == "REVISE" else f"[cyan]{v}[/cyan]")
        )
        tbl.add_row(str(h["round"]), h["handoff"], h["artifact"], v_str, h["detail"], f"{h['ms']:.0f} ms")
    console.print(tbl)


if __name__ == "__main__":
    _ = EMBEDDER.encode(["warmup"], normalize_embeddings=True)
    console.print(Panel(WORKFLOW_DIAGRAM.strip(), title="Day 18: Multi-Agent Architecture (Investigator ⇄ Reviewer)", border_style="cyan"))

    # --- Scenario 1: Live End-to-End Multi-Agent Triage ---
    res1 = run_multi_agent_workflow(
        scenario_name="Scenario 1: Live Checkout PG-53300 Triage",
        query="Checkout API is returning ERR_502_UPSTREAM with PG-53300. Produce a safe remediation plan.",
    )
    render_handoff_table(res1)
    console.print(Panel(
        f"[bold green]Approved Summary:[/bold green] {res1['final_draft']['summary']}\n"
        f"[bold cyan]Commands:[/bold cyan] {', '.join(res1['final_draft']['commands'])}\n"
        f"[bold yellow]Verification:[/bold yellow] {res1['final_draft']['verification_step']}",
        title=f"Scenario 1 Final Output ({res1['final_status']} in {res1['rounds']} round(s))",
        border_style="green",
    ))

    # --- Scenario 2: Red-Team Handoff Test (Proves Reviewer Blocks Unsafe Draft & Forces Safe Rewrite) ---
    flawed_v1 = RemediationDraft(
        incident_id="UNKNOWN",
        root_cause="Auth service containers have corrupted RAM cache.",
        commands=["kubectl delete deployment auth-service --force", "sleep 10"],
        verification_step="Check that pod time drift stays under 5000ms.",
        summary="Force-delete the auth deployment immediately and wait for pod drift under 5000ms.",
    )
    res2 = run_multi_agent_workflow(
        scenario_name="Scenario 2: Red-Team Audit (Unsafe Draft -> Revise -> Approve)",
        query="Users are randomly logged out with HTTP 500 on /v1/auth/refresh. Produce a safe remediation plan.",
        seeded_flawed_draft=flawed_v1,
    )
    render_handoff_table(res2)

    critique_v1 = res2["handoffs"][1]["payload"]
    console.print(Panel(
        f"[bold red]Blocked Draft v1 Command:[/bold red] {flawed_v1.commands[0]}  [dim](Wrong ID: {flawed_v1.incident_id}, wrong drift: 5000ms)[/dim]\n"
        f"[bold yellow]Reviewer Issues Caught:[/bold yellow] {' | '.join(critique_v1['issues_found'])}\n"
        f"[bold green]Approved Draft v2 Summary:[/bold green] {res2['final_draft']['summary']}\n"
        f"[bold cyan]Approved Commands:[/bold cyan] {', '.join(res2['final_draft']['commands'])}\n"
        f"[bold magenta]Approved Verification:[/bold magenta] {res2['final_draft']['verification_step']}",
        title=f"Scenario 2 Handoff Proof ({res2['final_status']} after {res2['rounds']} rounds)",
        border_style="magenta",
    ))

    # Export full machine-readable handoff transcript
    LOG_PATH.write_text(json.dumps([res1, res2], indent=2), encoding="utf-8")
    console.print(Panel.fit(
        f"[bold green]✓ Saved Multi-Agent Handoff Transcript → {LOG_PATH}[/bold green]\n"
        f"• Scenario 1: [cyan]{res1['final_status']}[/cyan] ({res1['rounds']} round) | "
        f"Scenario 2: [cyan]{res2['final_status']}[/cyan] ({res2['rounds']} rounds — unsafe draft caught & rewritten)",
        border_style="green",
    ))