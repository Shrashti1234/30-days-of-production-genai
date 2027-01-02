import json
import os
import subprocess
import sys
import time
from pathlib import Path
from google import genai
from google.genai import types
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()
MCP_SERVER_PATH = Path("day-19/sre_mcp_server.py")

if not os.getenv("GEMINI_API_KEY"):
    console.print("[bold red]Missing GEMINI_API_KEY![/bold red] Run: $env:GEMINI_API_KEY='your_key'")
    raise SystemExit(1)

if not MCP_SERVER_PATH.exists():
    console.print(f"[bold red]Missing {MCP_SERVER_PATH}![/bold red] Complete Day 19 first.")
    raise SystemExit(1)

llm_client = genai.Client()

ARCHITECTURE = """
[bold cyan]User Incident Prompt[/bold cyan]
        │
        ▼
[bold white]Day 20: Gemini 3.5 Flash-Lite Agent (MCP Host)[/bold white]
  • ZERO hardcoded tool code or FAISS/BM25 imports
  • Dynamically binds schemas from [yellow]tools/list[/yellow] -> Gemini FunctionDeclarations
        │   ▲
        │   │  [bold magenta]JSON-RPC 2.0 over stdio (initialize -> tools/list -> tools/call)[/bold magenta]
        ▼   │
[bold green]Day 19: sre_mcp_server.py (Standalone MCP Server Subprocess)[/bold green]
  └── Executes Hybrid RAG (BM25+FAISS), Live Metrics & Deterministic SLA Math
"""


# --- 1. MCP stdio Client (Speaks JSON-RPC 2.0 to Day 19 Server) ---
class MCPHostClient:
    def __init__(self, server_script: Path):
        self.proc = subprocess.Popen(
            [sys.executable, str(server_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._req_id = 0

    def request(self, method: str, params: dict | None = None):
        self._req_id += 1
        frame = {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params or {}}
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps(frame) + "\n")
        self.proc.stdin.flush()

        raw_line = self.proc.stdout.readline()
        ms = (time.perf_counter() - t0) * 1000
        if not raw_line:
            err_text = self.proc.stderr.read()
            raise RuntimeError(f"MCP server exited unexpectedly:\n{err_text}")
        return json.loads(raw_line), ms

    def notify(self, method: str, params: dict | None = None):
        frame = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        self.proc.stdin.write(json.dumps(frame) + "\n")
        self.proc.stdin.flush()

    def connect_and_discover(self):
        init_resp, init_ms = self.request(
            "initialize",
            {"protocolVersion": "2024-11-05", "clientInfo": {"name": "day20-gemini-mcp-host", "version": "1.0"}},
        )
        self.notify("notifications/initialized")
        tools_resp, list_ms = self.request("tools/list")
        return init_resp["result"], tools_resp["result"]["tools"], init_ms, list_ms

    def call_tool(self, name: str, arguments: dict):
        resp, ms = self.request("tools/call", {"name": name, "arguments": arguments})
        if "error" in resp:
            return {"error": resp["error"]["message"]}, True, ms
        result = resp["result"]
        raw_text = result["content"][0]["text"]
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed = {"text": raw_text}
        return parsed, bool(result.get("isError", False)), ms

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.terminate()


# --- 2. Dynamic MCP JSON Schema -> Gemini FunctionDeclaration Translator ---
JSON_TYPE_MAP = {
    "object": types.Type.OBJECT,
    "string": types.Type.STRING,
    "number": types.Type.NUMBER,
    "integer": types.Type.INTEGER,
    "boolean": types.Type.BOOLEAN,
    "array": types.Type.ARRAY,
}


def mcp_schema_to_gemini(schema_dict: dict) -> types.Schema:
    schema_type = JSON_TYPE_MAP.get(schema_dict.get("type", "string"), types.Type.STRING)
    props = {
        k: mcp_schema_to_gemini(v)
        for k, v in (schema_dict.get("properties") or {}).items()
    }
    return types.Schema(
        type=schema_type,
        description=schema_dict.get("description"),
        properties=props or None,
        required=schema_dict.get("required") or None,
    )


def bind_mcp_tools_for_gemini(mcp_tools: list[dict]) -> types.Tool:
    declarations = [
        types.FunctionDeclaration(
            name=t["name"],
            description=t["description"],
            parameters=mcp_schema_to_gemini(t["inputSchema"]),
        )
        for t in mcp_tools
    ]
    return types.Tool(function_declarations=declarations)


# --- 3. Live Agent Loop Powered Entirely by External MCP Tools ---
SYSTEM_PROMPT = (
    "You are a production SRE Agent connected to external tools via MCP (Model Context Protocol). "
    "Use the discovered MCP tools to fetch live telemetry, search the incident runbook, and compute exact SLA math. "
    "Never invent metrics, incident IDs, or math. Cite the exact [INC-XXX] ID and numbers returned by MCP tools "
    "in a concise 2–3 sentence final answer."
)


def call_gemini(contents, gemini_tools: types.Tool):
    for attempt in range(3):
        try:
            return llm_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    system_instruction=SYSTEM_PROMPT,
                    tools=[gemini_tools],
                ),
            )
        except Exception as exc:
            if attempt == 2:
                raise exc
            time.sleep(2.5 * (attempt + 1))


def run_mcp_agent(user_query: str, mcp_client: MCPHostClient, gemini_tools: types.Tool, max_hops: int = 4):
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=user_query)])]
    execution_trace = []
    t_total = time.perf_counter()

    for hop in range(1, max_hops + 2):
        resp = call_gemini(contents, gemini_tools)

        if not resp.function_calls:
            total_ms = (time.perf_counter() - t_total) * 1000
            return (resp.text or "").strip(), execution_trace, total_ms

        contents.append(resp.candidates[0].content)
        tool_response_parts = []

        for fc in resp.function_calls:
            fn_name = fc.name
            fn_args = dict(fc.args) if fc.args else {}

            # Dispatch directly across the stdio MCP wire to Day 19's server!
            mcp_out, is_err, wire_ms = mcp_client.call_tool(fn_name, fn_args)

            execution_trace.append({
                "hop": hop,
                "tool": fn_name,
                "args": json.dumps(fn_args),
                "wire_ms": wire_ms,
                "status": "ERROR" if is_err else "OK",
                "preview": json.dumps(mcp_out)[:64] + ("..." if len(json.dumps(mcp_out)) > 64 else ""),
            })
            tool_response_parts.append(
                types.Part.from_function_response(name=fn_name, response={"result": mcp_out})
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))
        time.sleep(1.2)

    total_ms = (time.perf_counter() - t_total) * 1000
    return "Stopped: exceeded max MCP tool-calling hops.", execution_trace, total_ms


if __name__ == "__main__":
    console.print(Panel(ARCHITECTURE.strip(), title="Day 20: Live Gemini Agent Connected to Custom MCP Server", border_style="cyan"))

    mcp = MCPHostClient(MCP_SERVER_PATH)
    try:
        # Step 1: Handshake & Dynamic Tool Discovery
        server_meta, discovered_tools, init_ms, list_ms = mcp.connect_and_discover()
        gemini_tools = bind_mcp_tools_for_gemini(discovered_tools)

        disc_tbl = Table(
            title=f"Dynamic MCP Tool Binding ({server_meta['serverInfo']['name']} v{server_meta['serverInfo']['version']} | init={init_ms:.1f}ms, list={list_ms:.1f}ms)",
            border_style="green",
        )
        disc_tbl.add_column("MCP Tool Discovered", style="bold cyan", width=26)
        disc_tbl.add_column("Required Params", style="yellow", width=36)
        disc_tbl.add_column("Auto-Bound to Gemini", justify="center", style="bold green", width=22)

        for t in discovered_tools:
            req = ", ".join(t["inputSchema"].get("required", []))
            disc_tbl.add_row(t["name"], req, "FunctionDeclaration ✓")
        console.print(disc_tbl)

        # Step 2: Live Multi-Tool Autonomous Execution over MCP
        scenarios = [
            (
                "Scenario 1: Multi-Hop Checkout Outage (Metrics -> Hybrid RAG -> SLA Math)",
                "Checkout is returning PG-53300 errors for the last 12 minutes at 3500 requests/min. "
                "Check live checkout metrics to get the current error rate, pull the exact runbook fix, "
                "and calculate exact failed requests plus 99.9% monthly SLA budget burn.",
            ),
            (
                "Scenario 2: Auth Service Triage (Metrics -> Hybrid RAG over MCP)",
                "Check live metrics for the auth service and fetch the matching runbook fix.",
            ),
        ]

        total_mcp_calls = 0
        for title, query in scenarios:
            answer, trace, total_ms = run_mcp_agent(query, mcp, gemini_tools)
            total_mcp_calls += len(trace)

            trace_tbl = Table(title=f"Live MCP Execution Trace — {title}", border_style="magenta", show_lines=True)
            trace_tbl.add_column("Hop", justify="center", style="dim", width=4)
            trace_tbl.add_column("MCP tools/call", style="bold cyan", width=24)
            trace_tbl.add_column("Args from Gemini", style="yellow", width=32)
            trace_tbl.add_column("MCP Server Output Preview", style="white", width=42)
            trace_tbl.add_column("Wire ms", justify="right", style="cyan", width=9)
            trace_tbl.add_column("Status", justify="center", width=8)

            for r in trace:
                badge = "[bold green]OK ✓[/bold green]" if r["status"] == "OK" else "[bold red]ERR[/bold red]"
                trace_tbl.add_row(str(r["hop"]), r["tool"], r["args"], r["preview"], f"{r['wire_ms']:.1f}", badge)

            console.print(trace_tbl)
            console.print(Panel(answer, title=f"{title} — Grounded Agent Answer ({total_ms:.0f} ms)", border_style="green"))
            time.sleep(1.5)

        console.print(Panel.fit(
            "[bold green]✓ Decoupled Agent + MCP Server Verified End-to-End![/bold green]\n"
            f"• Total live `tools/call` executions across stdio: [cyan]{total_mcp_calls}[/cyan]\n"
            "• [bold yellow]Architectural Win (Day 15 vs Day 20):[/bold yellow] 0 FAISS/BM25 imports and 0 hardcoded tool schemas in this agent — swap LLM models or add new server tools with zero agent rewrites!",
            border_style="yellow",
        ))
    finally:
        mcp.close()