import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Callable, Literal, Optional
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
DB_PATH = Path("day-17/agent_checkpoints.db")

if not os.getenv("GEMINI_API_KEY"):
    console.print("[bold red]Missing GEMINI_API_KEY![/bold red] Run: $env:GEMINI_API_KEY='your_key'")
    raise SystemExit(1)

client = genai.Client()

GRAPH_DIAGRAM = """
                        [bold cyan]START (User Query + thread_id)[/bold cyan]
                                      │
                                      ▼
                            [bold white]triage_router (LLM)[/bold white]
                 ┌────────────────────┼────────────────────┐
        [red](out_of_scope)[/red]         [green](incident_fix)[/green]      [magenta](followup_memory)[/magenta]
                 │                    │                    │
                 ▼                    ▼                    ▼
          [red]abstain_node[/red]      [cyan]retrieve_runbook[/cyan]      [magenta]memory_reply_node[/magenta]
                 │           (BM25 + FAISS RRF)            │
                 │                    │                    │
                 │          ┌─────────┴─────────┐          │
                 │     [yellow](HIGH risk)[/yellow]         [green](LOW risk)[/green]      │
                 │          ▼                   │          │
                 │  [bold yellow]human_approval_gate[/bold yellow]         │          │
                 │  (PAUSE -> SQLite DB)        │          │
                 │          │ (Resumed)         │          │
                 │          ▼                   ▼          │
                 │       [bold green]execute_and_respond[/bold green]               │
                 └────────────────────┼────────────────────┘
                                      ▼
                                 [bold cyan]END[/bold cyan]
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


# --- 1. Typed Agent State & SQLite Checkpointer (LangGraph-style Memory) ---
class AgentState(BaseModel):
    thread_id: str
    user_query: str
    intent: str = ""
    risk_level: str = "LOW"
    incident_id: str = ""
    runbook_context: str = ""
    proposed_command: str = ""
    human_approved: Optional[bool] = None
    status: str = "RUNNING"
    next_node: str = "triage_router"
    final_answer: str = ""
    visited_nodes: list[str] = Field(default_factory=list)
    memory_history: list[dict[str, str]] = Field(default_factory=list)


class TriageDecision(BaseModel):
    intent: Literal["incident_fix", "followup_memory", "out_of_scope"] = Field(
        ...,
        description=(
            "'incident_fix' for backend/SRE production errors or remediation requests; "
            "'followup_memory' if the user is asking about a previous turn in conversation history; "
            "'out_of_scope' for HR, Slack password, or unrelated non-SRE topics."
        ),
    )
    risk_level: Literal["LOW", "HIGH"] = Field(
        ...,
        description="'HIGH' if the request asks to terminate DB sessions, restart daemons, or mutate prod infra; else 'LOW'.",
    )
    reason: str = Field(..., description="Short one-line routing justification")


class SqliteCheckpointer:
    """Persists full graph state snapshots to SQLite keyed by thread_id."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    node_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    state_json TEXT NOT NULL
                )
                """
            )

    def save(self, state: AgentState, node_name: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO checkpoints (thread_id, node_name, status, state_json) VALUES (?, ?, ?, ?)",
                (state.thread_id, node_name, state.status, state.model_dump_json()),
            )

    def load_latest(self, thread_id: str) -> Optional[AgentState]:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT state_json FROM checkpoints WHERE thread_id = ? ORDER BY id DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
        return AgentState.model_validate_json(row[0]) if row else None

    def count_checkpoints(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            return conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]


# --- 2. Lightweight StateGraph Engine (Nodes + Conditional Edges + Interrupts) ---
class StateGraph:
    def __init__(self, checkpointer: SqliteCheckpointer):
        self.nodes: dict[str, Callable[[AgentState], AgentState]] = {}
        self.edges: dict[str, str] = {}
        self.conditional_edges: dict[str, Callable[[AgentState], str]] = {}
        self.checkpointer = checkpointer

    def add_node(self, name: str, fn: Callable[[AgentState], AgentState]):
        self.nodes[name] = fn

    def add_edge(self, src: str, dst: str):
        self.edges[src] = dst

    def add_conditional_edges(self, src: str, router_fn: Callable[[AgentState], str]):
        self.conditional_edges[src] = router_fn

    def run(self, state: AgentState, interrupt_before: set[str] | None = None) -> AgentState:
        interrupt_before = interrupt_before or set()
        current = state.next_node

        while current != "END":
            # Human-in-the-Loop Interrupt: pause and checkpoint before running sensitive node
            if current in interrupt_before and state.human_approved is None:
                state.status = "PAUSED_FOR_APPROVAL"
                state.next_node = current
                self.checkpointer.save(state, current)
                return state

            state = self.nodes[current](state)
            state.visited_nodes.append(current)

            if current in self.conditional_edges:
                next_node = self.conditional_edges[current](state)
            else:
                next_node = self.edges.get(current, "END")

            state.next_node = next_node
            if next_node == "END":
                state.status = "COMPLETED"
            self.checkpointer.save(state, current)
            current = next_node

        return state


# --- 3. LLM Helper & Graph Nodes ---
def call_gemini(prompt: str, schema=None):
    config = types.GenerateContentConfig(temperature=0.0)
    if schema is not None:
        config = types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=schema,
        )
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=config,
            )
            return resp.text.strip()
        except Exception as exc:
            if attempt == 2:
                raise exc
            time.sleep(2.5 * (attempt + 1))


def triage_router_node(state: AgentState) -> AgentState:
    history_text = json.dumps(state.memory_history[-4:]) if state.memory_history else "None"
    prompt = (
        "Classify the user's request for an SRE incident assistant.\n"
        f"Prior thread memory: {history_text}\n"
        f"Current user query: {state.user_query}\n"
    )
    decision = TriageDecision.model_validate_json(call_gemini(prompt, schema=TriageDecision))
    state.intent = decision.intent
    state.risk_level = decision.risk_level
    time.sleep(1.2)
    return state


def retrieve_runbook_node(state: AgentState) -> AgentState:
    hit = hybrid_search_runbook(state.user_query)
    state.incident_id = hit["incident_id"]
    state.runbook_context = hit["text"]
    fix_lines = [ln for ln in hit["text"].splitlines() if ln.startswith("Fix:")]
    state.proposed_command = fix_lines[0] if fix_lines else "Apply documented runbook remediation."
    return state


def human_approval_gate_node(state: AgentState) -> AgentState:
    if state.human_approved is False:
        state.final_answer = (
            f"CANCELLED by On-Call Engineer: Aborted high-risk remediation for [{state.incident_id}]. "
            "No production changes were executed."
        )
        state.memory_history.append({"user": state.user_query, "assistant": state.final_answer})
    return state


def execute_and_respond_node(state: AgentState) -> AgentState:
    approval_note = "Human approval verified." if state.risk_level == "HIGH" else "Low-risk read-only response."
    prompt = (
        "You are an on-call SRE assistant. Answer concisely in 2 sentences using ONLY the runbook context below.\n"
        f"Cite [{state.incident_id}] and note status: {approval_note}\n\n"
        f"Runbook Context:\n{state.runbook_context}\n\nUser Query: {state.user_query}"
    )
    state.final_answer = call_gemini(prompt)
    state.memory_history.append({
        "user": state.user_query,
        "incident_id": state.incident_id,
        "assistant": state.final_answer,
    })
    time.sleep(1.2)
    return state


def memory_reply_node(state: AgentState) -> AgentState:
    prompt = (
        "Answer the user's follow-up question concisely (1–2 sentences) using ONLY the persisted thread memory below.\n\n"
        f"Thread Memory:\n{json.dumps(state.memory_history, indent=2)}\n\nFollow-up Question: {state.user_query}"
    )
    state.final_answer = call_gemini(prompt)
    state.memory_history.append({"user": state.user_query, "assistant": state.final_answer})
    time.sleep(1.2)
    return state


def abstain_node(state: AgentState) -> AgentState:
    state.final_answer = (
        "OUT OF SCOPE (Conditional Branch): Corporate IT/non-SRE requests are blocked at the router node "
        "without invoking RAG or production tools."
    )
    state.memory_history.append({"user": state.user_query, "assistant": state.final_answer})
    return state


# --- 4. Wire the StateGraph ---
def build_sre_graph(checkpointer: SqliteCheckpointer) -> StateGraph:
    g = StateGraph(checkpointer)
    g.add_node("triage_router", triage_router_node)
    g.add_node("retrieve_runbook", retrieve_runbook_node)
    g.add_node("human_approval_gate", human_approval_gate_node)
    g.add_node("execute_and_respond", execute_and_respond_node)
    g.add_node("memory_reply_node", memory_reply_node)
    g.add_node("abstain_node", abstain_node)

    g.add_conditional_edges(
        "triage_router",
        lambda s: {
            "incident_fix": "retrieve_runbook",
            "followup_memory": "memory_reply_node",
            "out_of_scope": "abstain_node",
        }[s.intent],
    )
    g.add_conditional_edges(
        "retrieve_runbook",
        lambda s: "human_approval_gate" if s.risk_level == "HIGH" else "execute_and_respond",
    )
    g.add_conditional_edges(
        "human_approval_gate",
        lambda s: "execute_and_respond" if s.human_approved else "END",
    )
    g.add_edge("execute_and_respond", "END")
    g.add_edge("memory_reply_node", "END")
    g.add_edge("abstain_node", "END")
    return g


if __name__ == "__main__":
    if DB_PATH.exists():
        DB_PATH.unlink()  # Clean SQLite DB for fresh reproducible demo

    _ = EMBEDDER.encode(["warmup"], normalize_embeddings=True)
    checkpointer = SqliteCheckpointer(DB_PATH)
    graph = build_sre_graph(checkpointer)

    console.print(Panel(GRAPH_DIAGRAM.strip(), title="Day 17: Stateful Agent Graph (Nodes, Conditional Edges & HITL)", border_style="cyan"))

    runs = []

    # --- RUN 1A: High-Risk Prod Action -> Pauses at human_approval_gate & Checkpoints to SQLite ---
    s1a = AgentState(
        thread_id="INC-THREAD-01",
        user_query="Checkout is failing with PG-53300. Terminate idle Postgres sessions and fix the pool exhaustion.",
    )
    s1a = graph.run(s1a, interrupt_before={"human_approval_gate"})
    runs.append(("1A. High-Risk Alert (Interrupt)", s1a))

    # --- RUN 1B: Reload exact state from SQLite by thread_id & Resume after Human Approval ---
    resumed = checkpointer.load_latest("INC-THREAD-01")
    resumed.human_approved = True  # Simulated on-call engineer clicking "Approve"
    s1b = graph.run(resumed, interrupt_before={"human_approval_gate"})
    runs.append(("1B. Resumed from SQLite (Approved)", s1b))

    # --- RUN 1C: Follow-Up Turn on SAME thread_id (Tests Persistent Thread Memory!) ---
    prior = checkpointer.load_latest("INC-THREAD-01")
    s1c = AgentState(
        thread_id="INC-THREAD-01",
        user_query="Wait, which incident ID and PgBouncer setting did we just address?",
        memory_history=prior.memory_history,
    )
    s1c = graph.run(s1c, interrupt_before={"human_approval_gate"})
    runs.append(("1C. Same-Thread Memory Follow-Up", s1c))

    # --- RUN 2: New Thread Out-of-Scope Query (Conditional Early Exit) ---
    s2 = AgentState(
        thread_id="INC-THREAD-02",
        user_query="How do I reset my corporate Slack password?",
    )
    s2 = graph.run(s2, interrupt_before={"human_approval_gate"})
    runs.append(("2. Out-of-Scope Branch (Thread 02)", s2))

    # Render Execution Audit Table
    tbl = Table(title="Day 17: Stateful Graph Traversal & Checkpointing Trace", border_style="green", show_lines=True)
    tbl.add_column("Run / Scenario", style="bold white", width=26)
    tbl.add_column("Thread ID", justify="center", style="cyan", width=14)
    tbl.add_column("Status", justify="center", width=18)
    tbl.add_column("Graph Path Traversed", style="yellow", width=34)
    tbl.add_column("Result / Checkpoint Preview", style="white", width=36)

    for label, st in runs:
        badge = (
            f"[bold yellow]{st.status}[/bold yellow]"
            if "PAUSED" in st.status
            else f"[bold green]{st.status}[/bold green]"
        )
        path_str = " -> ".join(st.visited_nodes) + (f" -> [PAUSE:{st.next_node}]" if "PAUSED" in st.status else " -> END")
        preview = (
            f"Paused before prod fix: {st.proposed_command[:75]}..."
            if "PAUSED" in st.status
            else st.final_answer[:95] + ("..." if len(st.final_answer) > 95 else "")
        )
        tbl.add_row(label, st.thread_id, badge, path_str, preview)

    console.print(tbl)

    console.print(Panel.fit(
        f"[bold green]✓ Persistent SQLite Checkpointer Verified → {DB_PATH}[/bold green]\n"
        f"• Total State Snapshots Saved: [cyan]{checkpointer.count_checkpoints()}[/cyan] across 2 isolated threads\n"
        f"• [bold yellow]Run 1B Answer:[/bold yellow] {s1b.final_answer}\n"
        f"• [bold magenta]Run 1C Memory Recall:[/bold magenta] {s1c.final_answer}",
        border_style="magenta",
    ))