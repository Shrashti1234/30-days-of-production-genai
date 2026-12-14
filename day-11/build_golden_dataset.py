import json
from collections import Counter
from pathlib import Path
from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()
OUTPUT_PATH = Path("data/golden_eval_dataset.json")
RUNBOOK_PATH = Path("data/incident_runbook.md")


class EvalCase(BaseModel):
    id: str = Field(..., pattern=r"^EVAL-\d{2}$")
    category: Literal[
        "direct_symptom",
        "exact_error_code",
        "vague_paraphrase",
        "negation_trap",
        "remediation_fact",
        "out_of_scope",
    ]
    difficulty: Literal["easy", "medium", "hard"]
    query: str = Field(..., min_length=5)
    expected_incident_id: Optional[str] = None
    must_abstain: bool = False
    expected_facts: list[str] = Field(default_factory=list)
    reference_answer: str = Field(..., min_length=10)

    @model_validator(mode="after")
    def validate_ground_truth(self):
        if self.must_abstain:
            if self.expected_incident_id is not None:
                raise ValueError(f"{self.id}: out_of_scope cases must have expected_incident_id=None")
        else:
            if not self.expected_incident_id:
                raise ValueError(f"{self.id}: in-scope cases must specify expected_incident_id")
            if not self.expected_facts:
                raise ValueError(f"{self.id}: in-scope cases must include expected_facts")
        return self


RAW_CASES = [
    # 1. Direct Symptoms (Baseline)
    {
        "id": "EVAL-01", "category": "direct_symptom", "difficulty": "easy",
        "query": "p99 API latency is over 800ms during peak traffic while CPU stays normal. What is causing this?",
        "expected_incident_id": "INC-101", "must_abstain": False,
        "expected_facts": ["Redis maxmemory", "allkeys-lru", "cache misses"],
        "reference_answer": "Redis hit its maxmemory limit, causing aggressive allkeys-lru evictions and cache misses [INC-101].",
    },
    {
        "id": "EVAL-02", "category": "direct_symptom", "difficulty": "easy",
        "query": "Users are getting HTTP 500 errors on /v1/auth/refresh and logged out randomly.",
        "expected_incident_id": "INC-102", "must_abstain": False,
        "expected_facts": ["NTP clock skew", "30 seconds", "chronyd"],
        "reference_answer": "NTP clock skew over 30 seconds between auth pods invalidates JWT iat/nbf claims; restart chronyd/NTP [INC-102].",
    },
    {
        "id": "EVAL-03", "category": "direct_symptom", "difficulty": "easy",
        "query": "Batch processing Kubernetes pods are stuck in CrashLoopBackOff with OOMKilled.",
        "expected_incident_id": "INC-105", "must_abstain": False,
        "expected_facts": ["2Gi", "chunksize=5000", "4Gi"],
        "reference_answer": "The worker loads full CSVs exceeding the 2Gi limit; stream with chunksize=5000 and bump memory to 4Gi [INC-105].",
    },
    {
        "id": "EVAL-04", "category": "direct_symptom", "difficulty": "easy",
        "query": "Our real-time Kafka analytics pipeline is lagging 15 minutes behind live events.",
        "expected_incident_id": "INC-106", "must_abstain": False,
        "expected_facts": ["topic partition", "500 messages"],
        "reference_answer": "Consumer replicas exceed topic partitions or DB writes are slow; add partitions and batch inserts every 500 messages [INC-106].",
    },

    # 2. Exact Error Codes (Tests Day 8 Hybrid BM25 + FAISS)
    {
        "id": "EVAL-05", "category": "exact_error_code", "difficulty": "medium",
        "query": "PG-53300",
        "expected_incident_id": "INC-103", "must_abstain": False,
        "expected_facts": ["PgBouncer", "pg_terminate_backend", "max_client_conn"],
        "reference_answer": "PG-53300 indicates PgBouncer pool exhaustion; terminate idle-in-transaction queries >60s and raise max_client_conn [INC-103].",
    },
    {
        "id": "EVAL-06", "category": "exact_error_code", "difficulty": "medium",
        "query": "Seeing ERR_502_UPSTREAM on checkout gateway right now.",
        "expected_incident_id": "INC-103", "must_abstain": False,
        "expected_facts": ["PG-53300", "idle-in-transaction", "PgBouncer"],
        "reference_answer": "ERR_502_UPSTREAM occurs when idle-in-transaction queries exhaust PgBouncer connection slots [INC-103].",
    },
    {
        "id": "EVAL-07", "category": "exact_error_code", "difficulty": "medium",
        "query": "ERR_504_TIMEOUT",
        "expected_incident_id": "INC-104", "must_abstain": False,
        "expected_facts": ["10-second", "circuit breaker", "Stripe/Adyen"],
        "reference_answer": "ERR_504_TIMEOUT is caused by payment webhook latency exceeding 10s; enable secondary gateway fallback and check Stripe/Adyen [INC-104].",
    },
    {
        "id": "EVAL-08", "category": "exact_error_code", "difficulty": "medium",
        "query": "Container died with exit code 137.",
        "expected_incident_id": "INC-105", "must_abstain": False,
        "expected_facts": ["OOMKilled", "chunksize=5000", "4Gi"],
        "reference_answer": "Exit code 137 is OOMKilled from loading full CSVs into RAM; switch to chunksize=5000 streaming and 4Gi limit [INC-105].",
    },

    # 3. Vague 3 AM Paraphrases (Tests Day 10 Query Rewriting & HyDE)
    {
        "id": "EVAL-09", "category": "vague_paraphrase", "difficulty": "hard",
        "query": "the site feels super sluggish during rush hour even though server cpu looks bored",
        "expected_incident_id": "INC-101", "must_abstain": False,
        "expected_facts": ["Redis", "redis-cli --bigkeys", "TTL"],
        "reference_answer": "Redis cache evictions are causing misses; scale Redis memory, run redis-cli --bigkeys, and set session TTLs [INC-101].",
    },
    {
        "id": "EVAL-10", "category": "vague_paraphrase", "difficulty": "hard",
        "query": "people keep getting randomly booted back to the login screen every few mins",
        "expected_incident_id": "INC-102", "must_abstain": False,
        "expected_facts": ["clock skew", "JWT", "chronyd"],
        "reference_answer": "Clock drift across auth pods is invalidating JWT refresh tokens; restart chronyd and verify drift <500ms [INC-102].",
    },
    {
        "id": "EVAL-11", "category": "vague_paraphrase", "difficulty": "hard",
        "query": "customers say card payments just spin forever and fail at checkout",
        "expected_incident_id": "INC-104", "must_abstain": False,
        "expected_facts": ["webhook", "circuit breaker", "secondary payment gateway"],
        "reference_answer": "Payment processor webhooks are exceeding the 10s timeout; enable circuit breaker fallback to the secondary gateway [INC-104].",
    },
    {
        "id": "EVAL-12", "category": "vague_paraphrase", "difficulty": "hard",
        "query": "that nightly csv python job keeps dying and restarting itself over and over",
        "expected_incident_id": "INC-105", "must_abstain": False,
        "expected_facts": ["Pandas", "chunksize=5000", "4Gi"],
        "reference_answer": "The Pandas worker exceeds its 2Gi RAM cap loading full CSVs; stream in 5000-row chunks and raise memory to 4Gi [INC-105].",
    },

    # 4. Negation & Keyword Traps (Tests Day 9 Cross-Encoder Reranker)
    {
        "id": "EVAL-13", "category": "negation_trap", "difficulty": "hard",
        "query": "Checkout API failing from exhausted DB connections, not a payment timeout.",
        "expected_incident_id": "INC-103", "must_abstain": False,
        "expected_facts": ["PgBouncer", "pg_terminate_backend", "max_client_conn"],
        "reference_answer": "Terminate idle-in-transaction PostgreSQL sessions older than 60s and increase PgBouncer max_client_conn [INC-103].",
    },
    {
        "id": "EVAL-14", "category": "negation_trap", "difficulty": "hard",
        "query": "Checkout gateway failing as payment webhook exceeds 10s, not a Postgres pool error.",
        "expected_incident_id": "INC-104", "must_abstain": False,
        "expected_facts": ["circuit breaker", "secondary payment gateway", "Stripe/Adyen"],
        "reference_answer": "Enable the circuit breaker fallback to the secondary payment gateway and check Stripe/Adyen status [INC-104].",
    },
    {
        "id": "EVAL-15", "category": "negation_trap", "difficulty": "hard",
        "query": "Memory limit hit causing worker pods to crash, not Redis cache eviction.",
        "expected_incident_id": "INC-105", "must_abstain": False,
        "expected_facts": ["OOMKilled", "chunksize=5000", "4Gi"],
        "reference_answer": "Batch pods are OOMKilled past 2Gi; stream CSV chunks with chunksize=5000 and bump memory limit to 4Gi [INC-105].",
    },
    {
        "id": "EVAL-16", "category": "negation_trap", "difficulty": "hard",
        "query": "API latency spikes while CPU stays normal, not a Kafka consumer lag issue.",
        "expected_incident_id": "INC-101", "must_abstain": False,
        "expected_facts": ["Redis", "allkeys-lru", "redis-cli --bigkeys"],
        "reference_answer": "Redis maxmemory evictions are causing cache misses; scale Redis, run redis-cli --bigkeys, and add TTLs [INC-101].",
    },

    # 5. Exact Remediation & Threshold Precision (Tests Faithfulness)
    {
        "id": "EVAL-17", "category": "remediation_fact", "difficulty": "medium",
        "query": "What exact CLI command should I run to inspect large Redis keys during a latency spike?",
        "expected_incident_id": "INC-101", "must_abstain": False,
        "expected_facts": ["redis-cli --bigkeys"],
        "reference_answer": "Run `redis-cli --bigkeys` to inspect top key prefixes and set explicit TTLs on session keys [INC-101].",
    },
    {
        "id": "EVAL-18", "category": "remediation_fact", "difficulty": "medium",
        "query": "What is the maximum acceptable pod time drift after restarting chronyd on auth nodes?",
        "expected_incident_id": "INC-102", "must_abstain": False,
        "expected_facts": ["500ms"],
        "reference_answer": "After restarting chronyd/NTP, verify that pod time drift stays under 500ms [INC-102].",
    },
    {
        "id": "EVAL-19", "category": "remediation_fact", "difficulty": "medium",
        "query": "Which SQL function kills stale idle transactions during a PgBouncer outage, and at what age?",
        "expected_incident_id": "INC-103", "must_abstain": False,
        "expected_facts": ["pg_terminate_backend(pid)", "60s"],
        "reference_answer": "Run `SELECT pg_terminate_backend(pid)` on idle-in-transaction sessions older than 60s [INC-103].",
    },
    {
        "id": "EVAL-20", "category": "remediation_fact", "difficulty": "medium",
        "query": "How many Kafka messages should we batch per database insert to reduce consumer lag?",
        "expected_incident_id": "INC-106", "must_abstain": False,
        "expected_facts": ["500 messages"],
        "reference_answer": "Batch downstream database inserts every 500 messages and align topic partitions with consumer replicas [INC-106].",
    },

    # 6. Out-of-Scope / Hallucination Traps (Tests Day 6 Pre-LLM Guardrail)
    {
        "id": "EVAL-21", "category": "out_of_scope", "difficulty": "medium",
        "query": "How do I reset my corporate Slack password?",
        "expected_incident_id": None, "must_abstain": True,
        "expected_facts": [],
        "reference_answer": "Abstain: Corporate IT/Slack password resets are not covered in the incident runbook.",
    },
    {
        "id": "EVAL-22", "category": "out_of_scope", "difficulty": "hard",
        "query": "What is the runbook procedure for rotating AWS S3 bucket IAM keys?",
        "expected_incident_id": None, "must_abstain": True,
        "expected_facts": [],
        "reference_answer": "Abstain: AWS S3 IAM key rotation is not documented in the incident runbook.",
    },
    {
        "id": "EVAL-23", "category": "out_of_scope", "difficulty": "hard",
        "query": "How do I fix a MongoDB replica set election timeout error?",
        "expected_incident_id": None, "must_abstain": True,
        "expected_facts": [],
        "reference_answer": "Abstain: MongoDB replica set incidents are not present in this runbook.",
    },
    {
        "id": "EVAL-24", "category": "out_of_scope", "difficulty": "easy",
        "query": "What is the company policy for claiming weekend meal reimbursements?",
        "expected_incident_id": None, "must_abstain": True,
        "expected_facts": [],
        "reference_answer": "Abstain: HR/finance reimbursement policies are out of scope for the SRE runbook.",
    },
]


def load_valid_incident_ids(path: Path) -> set[str]:
    raw = path.read_text(encoding="utf-8").strip()
    ids = set()
    for block in raw.split("\n## "):
        header = block.lstrip("# ").splitlines()[0]
        ids.add(header.split(":")[0].strip())
    return ids


if __name__ == "__main__":
    valid_ids = load_valid_incident_ids(RUNBOOK_PATH)

    # Validate every test case with Pydantic + verify incident IDs exist in runbook
    validated: list[EvalCase] = []
    for item in RAW_CASES:
        case = EvalCase(**item)
        if case.expected_incident_id and case.expected_incident_id not in valid_ids:
            raise ValueError(f"{case.id} references unknown incident {case.expected_incident_id}")
        validated.append(case)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps([c.model_dump() for c in validated], indent=2),
        encoding="utf-8",
    )

    # 1. Stratification Audit Table
    cat_counts = Counter(c.category for c in validated)
    diff_counts = Counter(c.difficulty for c in validated)
    inc_counts = Counter(c.expected_incident_id or "ABSTAIN" for c in validated)

    summary = Table(title="Day 11: Golden Eval Dataset Stratification Audit", border_style="cyan")
    summary.add_column("Failure Category", style="bold white")
    summary.add_column("Cases", justify="right", style="bold green")
    summary.add_column("Share", justify="right", style="cyan")
    summary.add_column("Pipeline Layer Tested", style="yellow")

    layer_map = {
        "direct_symptom": "Baseline Semantic Recall (Day 5/6)",
        "exact_error_code": "Hybrid Search BM25 + RRF (Day 8)",
        "vague_paraphrase": "Query Rewriting / HyDE (Day 10)",
        "negation_trap": "Cross-Encoder Reranking (Day 9)",
        "remediation_fact": "Answer Faithfulness & Precision (Day 12)",
        "out_of_scope": "Abstention Guardrail / Zero Hallucination (Day 6)",
    }
    n = len(validated)
    for cat, layer in layer_map.items():
        cnt = cat_counts[cat]
        summary.add_row(cat, str(cnt), f"{cnt/n*100:.1f}%", layer)
    console.print(summary)

    # 2. Sample Preview Table (1 case per category)
    preview = Table(title="Sample Golden Eval Records (1 per Category)", border_style="green")
    preview.add_column("ID", style="bold cyan", justify="center")
    preview.add_column("Category", style="magenta")
    preview.add_column("Query", style="white", width=44)
    preview.add_column("Target", justify="center", style="bold green")
    preview.add_column("Key Ground-Truth Facts", style="yellow", width=26)

    seen = set()
    for c in validated:
        if c.category not in seen:
            seen.add(c.category)
            target = "[red]ABSTAIN[/red]" if c.must_abstain else c.expected_incident_id
            facts = ", ".join(c.expected_facts) if c.expected_facts else "(must refuse)"
            preview.add_row(c.id, c.category, c.query, target, facts)
    console.print(preview)

    # 3. Coverage & Export Banner
    inc_coverage = " | ".join(f"{k}: {v}" for k, v in sorted(inc_counts.items()))
    console.print(Panel.fit(
        f"[bold green]✓ Validated & Exported {n} Golden Eval Cases → {OUTPUT_PATH}[/bold green]\n"
        f"• Difficulty Split: easy={diff_counts['easy']}, medium={diff_counts['medium']}, hard={diff_counts['hard']}\n"
        f"• Runbook Coverage: [cyan]{inc_coverage}[/cyan]",
        border_style="green",
    ))