import json
import os
import re
import sys
from pathlib import Path

# CRITICAL MCP STDIO RULE:
# stdout is reserved EXCLUSIVELY for JSON-RPC 2.0 frames.
# Redirect sys.stdout -> sys.stderr before importing ML libs so stray prints/warnings never corrupt the wire.
RPC_OUT = sys.stdout
sys.stdout = sys.stderr
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

ROOT_DIR = Path(__file__).resolve().parent.parent
RUNBOOK_PATH = ROOT_DIR / "data" / "incident_runbook.md"
INDEX_PATH = ROOT_DIR / "day-05" / "runbook.faiss"
GOLDEN_PATH = ROOT_DIR / "data" / "golden_eval_dataset.json"

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "sre-runbook-mcp", "version": "1.0.0"}

# Lazy-loaded Week 2 Hybrid RAG state (keeps MCP `initialize` handshake instant)
_RAG_CACHE = None


def tokenize_tech(text: str):
    return re.findall(r"[a-z0-9_-]+", text.lower())


def _get_rag_engine():
    global _RAG_CACHE
    if _RAG_CACHE is None:
        import faiss
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        raw = RUNBOOK_PATH.read_text(encoding="utf-8").strip()
        sections = []
        for block in raw.split("\n## "):
            block = block.lstrip("# ").strip()
            lines = block.splitlines()
            inc_id = lines[0].split(":")[0].strip()
            sections.append({"id": inc_id, "title": lines[0], "text": block})

        bm25 = BM25Okapi([tokenize_tech(s["text"]) for s in sections])
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
        index = faiss.read_index(str(INDEX_PATH))
        _RAG_CACHE = (sections, bm25, embedder, index)
    return _RAG_CACHE


# --- 1. MCP Tool Implementations ---
def tool_search_incident_runbook(query: str) -> dict:
    sections, bm25, embedder, index = _get_rag_engine()
    b_scores = bm25.get_scores(tokenize_tech(query))
    b_hits = sorted([(i, float(s)) for i, s in enumerate(b_scores) if s > 0], key=lambda x: x[1], reverse=True)

    q_vec = embedder.encode([query], normalize_embeddings=True).astype("float32")
    v_scores, v_idxs = index.search(q_vec, k=len(sections))
    v_hits = [(int(i), float(s)) for i, s in zip(v_idxs[0], v_scores[0])]

    rrf = {}
    for rank, (doc_idx, _) in enumerate(b_hits, start=1):
        rrf[doc_idx] = rrf.get(doc_idx, 0.0) + 1.0 / (60 + rank)
    for rank, (doc_idx, _) in enumerate(v_hits, start=1):
        rrf[doc_idx] = rrf.get(doc_idx, 0.0) + 1.0 / (60 + rank)

    best_idx, best_score = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[0]
    hit = sections[best_idx]
    return {"incident_id": hit["id"], "rrf_score": round(best_score, 4), "runbook_entry": hit["text"]}


def tool_check_service_metrics(service_name: str) -> dict:
    snapshot = {
        "checkout": {"status": "DEGRADED", "p99_ms": 2140, "error_rate_pct": 12.5, "pgbouncer_pool_used": "99% (198/200)"},
        "redis": {"status": "WARNING", "p99_ms": 860, "evictions_per_sec": 420, "memory_used": "98%"},
        "auth": {"status": "DEGRADED", "http_500_rate_pct": 6.4, "ntp_drift_ms": 34200},
        "kafka": {"status": "WARNING", "consumer_lag_mins": 17, "active_consumers": 8, "partitions": 6},
    }
    key = service_name.strip().lower()
    if key in snapshot:
        return {"service": key, **snapshot[key]}
    raise ValueError(f"Unknown service '{service_name}'. Available: {list(snapshot.keys())}")


def tool_calculate_sla_impact(downtime_minutes: float, requests_per_minute: int, error_rate_pct: float) -> dict:
    downtime = float(downtime_minutes)
    rpm = int(requests_per_minute)
    err_pct = float(error_rate_pct)
    total_reqs = int(downtime * rpm)
    failed_reqs = int(round(total_reqs * (err_pct / 100.0)))
    effective_downtime = downtime * (err_pct / 100.0)
    budget_burned_pct = (effective_downtime / 43.2) * 100.0
    return {
        "total_requests": total_reqs,
        "failed_requests": failed_reqs,
        "effective_downtime_mins": round(effective_downtime, 2),
        "monthly_99_9_sla_budget_burned_pct": round(budget_burned_pct, 2),
    }


TOOL_HANDLERS = {
    "search_incident_runbook": tool_search_incident_runbook,
    "check_service_metrics": tool_check_service_metrics,
    "calculate_sla_impact": tool_calculate_sla_impact,
}

# Official MCP Tool Manifest (JSON Schema inputSchema)
TOOL_DEFINITIONS = [
    {
        "name": "search_incident_runbook",
        "description": "Hybrid RAG (BM25 + FAISS RRF) search over the production SRE incident runbook.",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Error code (e.g. PG-53300) or symptom"}},
            "required": ["query"],
        },
    },
    {
        "name": "check_service_metrics",
        "description": "Fetch live telemetry for a backend service (checkout, redis, auth, kafka).",
        "inputSchema": {
            "type": "object",
            "properties": {"service_name": {"type": "string", "description": "Backend service name"}},
            "required": ["service_name"],
        },
    },
    {
        "name": "calculate_sla_impact",
        "description": "Compute exact failed requests and 99.9% monthly SLA budget burn.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "downtime_minutes": {"type": "number", "description": "Incident duration in minutes"},
                "requests_per_minute": {"type": "integer", "description": "Requests per minute"},
                "error_rate_pct": {"type": "number", "description": "Error rate percentage"},
            },
            "required": ["downtime_minutes", "requests_per_minute", "error_rate_pct"],
        },
    },
]

# Official MCP Resource Manifest (Read-Only Local Files Exposed via URIs)
RESOURCE_DEFINITIONS = [
    {
        "uri": "runbook://incidents/raw",
        "name": "Production Incident Runbook",
        "description": "Full Markdown SRE incident runbook (INC-101..INC-106).",
        "mimeType": "text/markdown",
    },
    {
        "uri": "evals://golden/summary",
        "name": "Golden Eval Dataset Metadata",
        "description": "Stratification summary of Day 11's 24-case Golden Eval Dataset.",
        "mimeType": "application/json",
    },
]


def read_resource(uri: str) -> dict:
    if uri == "runbook://incidents/raw":
        text = RUNBOOK_PATH.read_text(encoding="utf-8")
        return {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": text}]}
    if uri == "evals://golden/summary":
        cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
        summary = {
            "total_cases": len(cases),
            "categories": sorted({c["category"] for c in cases}),
            "in_scope": sum(1 for c in cases if not c["must_abstain"]),
            "out_of_scope": sum(1 for c in cases if c["must_abstain"]),
        }
        return {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(summary, indent=2)}]}
    raise FileNotFoundError(f"Unknown MCP resource URI: {uri}")


# --- 2. JSON-RPC 2.0 Request Dispatcher ---
def send_jsonrpc(payload: dict):
    RPC_OUT.write(json.dumps(payload) + "\n")
    RPC_OUT.flush()


def handle_request(msg: dict):
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    # JSON-RPC Notifications (no `id`) must not send a response
    if req_id is None:
        return

    try:
        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": SERVER_INFO,
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOL_DEFINITIONS}
        elif method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            if name not in TOOL_HANDLERS:
                send_jsonrpc({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool '{name}' blocked by MCP server allowlist"},
                })
                return
            try:
                out = TOOL_HANDLERS[name](**args)
                result = {"content": [{"type": "text", "text": json.dumps(out, indent=2)}], "isError": False}
            except Exception as tool_exc:
                result = {"content": [{"type": "text", "text": json.dumps({"error": str(tool_exc)})}], "isError": True}
        elif method == "resources/list":
            result = {"resources": RESOURCE_DEFINITIONS}
        elif method == "resources/read":
            result = read_resource(params.get("uri", ""))
        else:
            send_jsonrpc({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })
            return

        send_jsonrpc({"jsonrpc": "2.0", "id": req_id, "result": result})
    except Exception as exc:
        send_jsonrpc({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(exc)}})


def serve_stdio():
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            send_jsonrpc({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue
        handle_request(msg)


if __name__ == "__main__":
    serve_stdio()