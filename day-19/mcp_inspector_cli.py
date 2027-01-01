import json
import subprocess
import sys
import time
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()
SERVER_SCRIPT = Path("day-19/sre_mcp_server.py")

MCP_DIAGRAM = """
[bold cyan]Any MCP Host / Client[/bold cyan]  (Day 20 Gemini Agent | VS Code Copilot | Claude Desktop)
          │   ▲
          │   │   [yellow]JSON-RPC 2.0 over stdio (stdin / stdout pipes)[/yellow]
          │   │   1. initialize -> capabilities handshake
          │   │   2. tools/list & resources/list -> dynamic discovery
          ▼   │   3. tools/call & resources/read -> sandboxed execution
[bold green]day-19/sre_mcp_server.py[/bold green]
  ├── [bold white]Tools:[/bold white]     search_incident_runbook (Day 8 Hybrid RAG), check_service_metrics, calculate_sla_impact
  └── [bold magenta]Resources:[/bold magenta] runbook://incidents/raw, evals://golden/summary
"""


class MCPStdioClient:
    """Minimal MCP client speaking JSON-RPC 2.0 over subprocess stdio pipes."""

    def __init__(self, server_path: Path):
        self.proc = subprocess.Popen(
            [sys.executable, str(server_path)],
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

        raw_resp = self.proc.stdout.readline()
        ms = (time.perf_counter() - t0) * 1000
        if not raw_resp:
            err_out = self.proc.stderr.read()
            raise RuntimeError(f"MCP server closed unexpectedly. stderr:\n{err_out}")
        return json.loads(raw_resp), ms

    def notify(self, method: str, params: dict | None = None):
        frame = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        self.proc.stdin.write(json.dumps(frame) + "\n")
        self.proc.stdin.flush()

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.terminate()


if __name__ == "__main__":
    console.print(Panel(MCP_DIAGRAM.strip(), title="Day 19: Model Context Protocol (MCP) Architecture", border_style="cyan"))

    client = MCPStdioClient(SERVER_SCRIPT)
    wire_trace = []

    try:
        # 1. Protocol Handshake
        init_resp, ms = client.request(
            "initialize",
            {"protocolVersion": "2024-11-05", "clientInfo": {"name": "day19-mcp-inspector", "version": "1.0"}},
        )
        srv = init_resp["result"]["serverInfo"]
        wire_trace.append(("initialize", "{}", f"protocol={init_resp['result']['protocolVersion']}, server={srv['name']}", ms, "OK"))
        client.notify("notifications/initialized")

        # 2. Dynamic Capability Discovery
        tools_resp, ms = client.request("tools/list")
        tools = tools_resp["result"]["tools"]
        wire_trace.append(("tools/list", "{}", f"Discovered {len(tools)} MCP tools", ms, "OK"))

        res_resp, ms = client.request("resources/list")
        resources = res_resp["result"]["resources"]
        wire_trace.append(("resources/list", "{}", f"Discovered {len(resources)} MCP resources", ms, "OK"))

        # 3. Read a Local Resource via MCP URI
        read_resp, ms = client.request("resources/read", {"uri": "evals://golden/summary"})
        res_text = read_resp["result"]["contents"][0]["text"].replace("\n", " ")
        wire_trace.append(("resources/read", '{"uri": "evals://golden/summary"}', res_text[:68] + "...", ms, "OK"))

        # 4. Live MCP Tool Call #1: Week 2 Hybrid RAG over stdio!
        rag_args = {"name": "search_incident_runbook", "arguments": {"query": "PG-53300"}}
        rag_resp, ms = client.request("tools/call", rag_args)
        rag_data = json.loads(rag_resp["result"]["content"][0]["text"])
        wire_trace.append((
            "tools/call",
            'search_incident_runbook("PG-53300")',
            f"Matched {rag_data['incident_id']} (RRF={rag_data['rrf_score']})",
            ms,
            "OK",
        ))

        # 5. Live MCP Tool Call #2: Deterministic SLA Math
        sla_args = {
            "name": "calculate_sla_impact",
            "arguments": {"downtime_minutes": 15, "requests_per_minute": 2800, "error_rate_pct": 6.4},
        }
        sla_resp, ms = client.request("tools/call", sla_args)
        sla_data = json.loads(sla_resp["result"]["content"][0]["text"])
        wire_trace.append((
            "tools/call",
            "calculate_sla_impact(15, 2800, 6.4)",
            f"failed_reqs={sla_data['failed_requests']}, sla_burn={sla_data['monthly_99_9_sla_budget_burned_pct']}%",
            ms,
            "OK",
        ))

        # 6. Security Check: Unknown Tool Rejection (JSON-RPC -32601)
        bad_resp, ms = client.request("tools/call", {"name": "drop_production_db", "arguments": {}})
        err = bad_resp["error"]
        wire_trace.append((
            "tools/call",
            'drop_production_db()  [Adversarial]',
            f"code={err['code']}: {err['message'][:52]}",
            ms,
            "BLOCKED",
        ))

    finally:
        client.close()

    # Table 1: Discovered Capabilities
    cap_tbl = Table(title="MCP Server Capabilities Discovered Dynamically", border_style="green")
    cap_tbl.add_column("Type", justify="center", style="bold cyan", width=10)
    cap_tbl.add_column("Name / URI", style="bold white", width=28)
    cap_tbl.add_column("Contract / Description", style="yellow", width=62)

    for t in tools:
        req = ", ".join(t["inputSchema"].get("required", []))
        cap_tbl.add_row("TOOL", t["name"], f"{t['description']} [dim](args: {req})[/dim]")
    for r in resources:
        cap_tbl.add_row("RESOURCE", r["uri"], f"{r['description']} [dim]({r['mimeType']})[/dim]")
    console.print(cap_tbl)

    # Table 2: Live JSON-RPC 2.0 Wire Trace
    trace_tbl = Table(title="Live MCP JSON-RPC 2.0 over stdio Wire Trace", border_style="magenta", show_lines=True)
    trace_tbl.add_column("Method", style="bold cyan", width=16)
    trace_tbl.add_column("Client Request", style="white", width=34)
    trace_tbl.add_column("Server Response Preview", style="yellow", width=48)
    trace_tbl.add_column("Latency", justify="right", style="dim", width=10)
    trace_tbl.add_column("Status", justify="center", width=10)

    for method, req, resp_preview, ms, status in wire_trace:
        badge = f"[bold green]{status} ✓[/bold green]" if status == "OK" else f"[bold red]{status} ✓[/bold red]"
        trace_tbl.add_row(method, req, resp_preview, f"{ms:.1f} ms", badge)
    console.print(trace_tbl)

    console.print(Panel.fit(
        f"[bold green]✓ Custom MCP Server Verified over stdio ({SERVER_SCRIPT})[/bold green]\n"
        f"• Handshake latency: [cyan]{wire_trace[0][3]:.1f} ms[/cyan] (lazy ML loading prevents client timeout)\n"
        "• [bold yellow]Next (Day 20):[/bold yellow] Connect our Gemini 3.5 Flash-Lite Agent to this exact MCP server with ZERO hardcoded tool schemas!",
        border_style="green",
    ))