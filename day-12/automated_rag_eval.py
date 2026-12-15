import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
import faiss
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sentence_transformers import CrossEncoder, SentenceTransformer

console = Console()
RUNBOOK_PATH = Path("data/incident_runbook.md")
INDEX_PATH = Path("day-05/runbook.faiss")
GOLDEN_PATH = Path("data/golden_eval_dataset.json")
REPORT_PATH = Path("day-12/eval_scorecard.json")

FAISS_MIN_SCORE = 0.35     # Week 1 (Day 6) cosine abstention threshold
RERANK_MIN_LOGIT = -2.5    # Week 2 (Day 9) Cross-Encoder logit abstention threshold

if not os.getenv("GEMINI_API_KEY"):
    console.print("[bold red]Missing GEMINI_API_KEY![/bold red] Run: $env:GEMINI_API_KEY='your_key'")
    raise SystemExit(1)

client = genai.Client()


class JudgeVerdict(BaseModel):
    faithfulness: float = Field(..., ge=0.0, le=1.0, description="1.0 if all claims are strictly supported by context")
    relevancy: float = Field(..., ge=0.0, le=1.0, description="1.0 if answer directly solves the user query")
    reason: str = Field(..., description="One concise sentence explaining the score")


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


def retrieve_v1_faiss(query: str, index, embedder, sections):
    """Week 1 Baseline: Dense FAISS search + 0.35 cosine guardrail."""
    q_vec = embedder.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(q_vec, k=len(sections))
    ranked = [(sections[int(i)]["id"], float(s), sections[int(i)]) for i, s in zip(idxs[0], scores[0])]
    abstained = ranked[0][1] < FAISS_MIN_SCORE
    return ranked, abstained


def retrieve_v2_hybrid_rerank(query: str, bm25, index, embedder, reranker, sections, k_rrf: int = 60):
    """Week 2 Pipeline: BM25 + FAISS (RRF) -> Cross-Encoder Rerank + logit guardrail."""
    b_scores = bm25.get_scores(tokenize_tech(query))
    b_hits = sorted([(i, float(s)) for i, s in enumerate(b_scores) if s > 0], key=lambda x: x[1], reverse=True)

    q_vec = embedder.encode([query], normalize_embeddings=True).astype("float32")
    v_scores, v_idxs = index.search(q_vec, k=len(sections))
    v_hits = [(int(i), float(s)) for i, s in zip(v_idxs[0], v_scores[0])]

    rrf = {}
    for rank, (doc_idx, _) in enumerate(b_hits, start=1):
        rrf[doc_idx] = rrf.get(doc_idx, 0.0) + 1.0 / (k_rrf + rank)
    for rank, (doc_idx, _) in enumerate(v_hits, start=1):
        rrf[doc_idx] = rrf.get(doc_idx, 0.0) + 1.0 / (k_rrf + rank)

    candidates = [doc_idx for doc_idx, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)]
    pairs = [(query, sections[i]["text"]) for i in candidates]
    logits = reranker.predict(pairs)

    ranked = sorted(
        [(sections[i]["id"], float(logit), sections[i]) for i, logit in zip(candidates, logits)],
        key=lambda x: x[1],
        reverse=True,
    )
    abstained = ranked[0][1] < RERANK_MIN_LOGIT
    return ranked, abstained


def call_gemini_with_retry(prompt: str, schema=None):
    """Call Gemini 3.5 Flash-Lite with simple backoff for free-tier rate limits."""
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


def generate_grounded_answer(query: str, top_docs):
    context = "\n\n".join(doc["text"] for _, _, doc in top_docs)
    prompt = (
        "You are an on-call SRE assistant. Answer ONLY using the runbook context below.\n"
        "Cite the incident ID (e.g., [INC-101]) and keep the answer under 3 concise sentences.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}"
    )
    return call_gemini_with_retry(prompt), context


def llm_judge(query: str, context: str, answer: str, reference: str) -> JudgeVerdict:
    prompt = (
        "You are an impartial RAG evaluator. Score the AI Answer strictly against the Retrieved Context.\n"
        "- faithfulness (0.0 to 1.0): Are ALL claims in the Answer directly supported by the Retrieved Context? Penalize any invented facts.\n"
        "- relevancy (0.0 to 1.0): Does the Answer directly resolve the User Query compared to the Reference Answer?\n\n"
        f"User Query: {query}\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Reference Answer: {reference}\n\n"
        f"AI Answer: {answer}"
    )
    raw_json = call_gemini_with_retry(prompt, schema=JudgeVerdict)
    return JudgeVerdict.model_validate_json(raw_json)


def evaluate_retrieval_suite(cases, retriever_fn):
    in_scope = [c for c in cases if not c["must_abstain"]]
    oos = [c for c in cases if c["must_abstain"]]

    r1 = r2 = mrr = 0.0
    in_scope_ok = 0
    oos_ok = 0
    per_cat = defaultdict(lambda: {"ok": 0, "total": 0})

    for c in in_scope:
        ranked, abstained = retriever_fn(c["query"])
        ids = [doc_id for doc_id, _, _ in ranked]
        target = c["expected_incident_id"]
        hit1 = (not abstained) and (ids[0] == target)
        hit2 = (not abstained) and (target in ids[:2])

        r1 += int(hit1)
        r2 += int(hit2)
        in_scope_ok += int(not abstained)
        if not abstained and target in ids:
            mrr += 1.0 / (ids.index(target) + 1)

        per_cat[c["category"]]["ok"] += int(hit1)
        per_cat[c["category"]]["total"] += 1

    for c in oos:
        _, abstained = retriever_fn(c["query"])
        oos_ok += int(abstained)
        per_cat[c["category"]]["ok"] += int(abstained)
        per_cat[c["category"]]["total"] += 1

    return {
        "recall_at_1": r1 / len(in_scope),
        "recall_at_2": r2 / len(in_scope),
        "mrr": mrr / len(in_scope),
        "oos_abstention": oos_ok / len(oos),
        "overall_pass": (r1 + oos_ok) / len(cases),
        "per_cat": dict(per_cat),
    }


if __name__ == "__main__":
    sections = load_sections(RUNBOOK_PATH)
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

    bm25 = BM25Okapi([tokenize_tech(s["text"]) for s in sections])
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index(str(INDEX_PATH))
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    v1_fn = lambda q: retrieve_v1_faiss(q, index, embedder, sections)
    v2_fn = lambda q: retrieve_v2_hybrid_rerank(q, bm25, index, embedder, reranker, sections)

    # --- PART 1: Full 24-Case Retrieval & Guardrail Benchmark ---
    v1_res = evaluate_retrieval_suite(cases, v1_fn)
    v2_res = evaluate_retrieval_suite(cases, v2_fn)

    comp = Table(title="Part 1: Automated Retrieval & Guardrail Eval (All 24 Golden Cases)", border_style="cyan")
    comp.add_column("Metric", style="bold white")
    comp.add_column("Week 1: FAISS Only", justify="right", style="yellow")
    comp.add_column("Week 2: Hybrid + Rerank", justify="right", style="bold green")
    comp.add_column("Delta", justify="right", style="cyan")

    rows = [
        ("Context Recall@1 (20 in-scope)", v1_res["recall_at_1"], v2_res["recall_at_1"]),
        ("Context Recall@2 (20 in-scope)", v1_res["recall_at_2"], v2_res["recall_at_2"]),
        ("Mean Reciprocal Rank (MRR)", v1_res["mrr"], v2_res["mrr"]),
        ("Out-of-Scope Abstention (4 traps)", v1_res["oos_abstention"], v2_res["oos_abstention"]),
        ("Overall 24-Case Pass Rate", v1_res["overall_pass"], v2_res["overall_pass"]),
    ]
    for label, a, b in rows:
        diff = (b - a) * 100
        delta_str = f"[green]+{diff:.1f}%[/green]" if diff > 0 else (f"[red]{diff:.1f}%[/red]" if diff < 0 else "[dim]0.0%[/dim]")
        comp.add_row(label, f"{a*100:.1f}%", f"{b*100:.1f}%", delta_str)
    console.print(comp)

    # Per-category breakdown
    cat_tbl = Table(title="Per-Category Failure Slice Breakdown (Pass Rate)", border_style="magenta")
    cat_tbl.add_column("Category", style="bold white")
    cat_tbl.add_column("Week 1 (FAISS)", justify="center")
    cat_tbl.add_column("Week 2 (Hybrid+Rerank)", justify="center")

    for cat in v1_res["per_cat"]:
        c1, c2 = v1_res["per_cat"][cat], v2_res["per_cat"][cat]
        s1 = f"{c1['ok']}/{c1['total']}"
        s2 = f"[green]{c2['ok']}/{c2['total']}[/green]" if c2["ok"] >= c1["ok"] else f"[red]{c2['ok']}/{c2['total']}[/red]"
        cat_tbl.add_row(cat, s1, s2)
    console.print(cat_tbl)

    # --- PART 2: End-to-End Generation + LLM-as-a-Judge (1 Case per Category = 6 Cases) ---
    sampled, seen_cats = [], set()
    for c in cases:
        if c["category"] not in seen_cats:
            seen_cats.add(c["category"])
            sampled.append(c)

    judge_tbl = Table(title="Part 2: End-to-End LLM-as-a-Judge Eval (Week 2 Pipeline — 6 Stratified Slices)", border_style="green")
    judge_tbl.add_column("ID", style="bold cyan", justify="center")
    judge_tbl.add_column("Category", style="magenta")
    judge_tbl.add_column("Fact Recall", justify="right", style="yellow")
    judge_tbl.add_column("Faithfulness", justify="right", style="green")
    judge_tbl.add_column("Relevancy", justify="right", style="cyan")
    judge_tbl.add_column("Judge Verdict", style="white", width=44)

    judge_records = []
    for c in sampled:
        ranked, abstained = v2_fn(c["query"])

        if c["must_abstain"]:
            if abstained:
                f_rec, faith, rel = 1.0, 1.0, 1.0
                reason = "Blocked before LLM call (0 tokens spent)."
            else:
                f_rec, faith, rel = 0.0, 0.0, 0.0
                reason = "Guardrail miss: answered an out-of-scope query."
        elif abstained:
            f_rec, faith, rel = 0.0, 1.0, 0.0
            reason = "False abstention on a valid runbook incident."
        else:
            answer, ctx = generate_grounded_answer(c["query"], ranked[:2])
            hits = sum(1 for fact in c["expected_facts"] if fact.lower() in answer.lower())
            f_rec = hits / len(c["expected_facts"])
            time.sleep(1.5)
            verdict = llm_judge(c["query"], ctx, answer, c["reference_answer"])
            faith, rel, reason = verdict.faithfulness, verdict.relevancy, verdict.reason
            time.sleep(1.5)

        judge_records.append({"id": c["id"], "category": c["category"], "fact_recall": f_rec, "faithfulness": faith, "relevancy": rel, "reason": reason})
        judge_tbl.add_row(c["id"], c["category"], f"{f_rec*100:.0f}%", f"{faith:.2f}", f"{rel:.2f}", reason)

    console.print(judge_tbl)

    avg_faith = sum(r["faithfulness"] for r in judge_records) / len(judge_records)
    avg_rel = sum(r["relevancy"] for r in judge_records) / len(judge_records)
    avg_fact = sum(r["fact_recall"] for r in judge_records) / len(judge_records)

    # Save structured scorecard for Day 14 Week 2 Recap
    REPORT_PATH.write_text(
        json.dumps(
            {
                "week1_faiss": v1_res,
                "week2_hybrid_rerank": v2_res,
                "llm_judge_summary": {
                    "avg_fact_recall": round(avg_fact, 3),
                    "avg_faithfulness": round(avg_faith, 3),
                    "avg_relevancy": round(avg_rel, 3),
                },
                "llm_judge_cases": judge_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    console.print(Panel.fit(
        f"[bold green]✓ Automated RAG Eval Complete → Saved to {REPORT_PATH}[/bold green]\n"
        f"• Overall 24-Case Retrieval/Guardrail Lift: [yellow]{v1_res['overall_pass']*100:.1f}%[/yellow] → [bold green]{v2_res['overall_pass']*100:.1f}%[/bold green]\n"
        f"• LLM-as-a-Judge Averages: Faithfulness=[bold green]{avg_faith:.2f}[/bold green] | Relevancy=[cyan]{avg_rel:.2f}[/cyan] | Fact Recall=[yellow]{avg_fact*100:.0f}%[/yellow]",
        border_style="green",
    ))