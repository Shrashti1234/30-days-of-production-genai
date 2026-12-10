
# 30 Days of Production GenAI

Building a production-grade RAG & Agentic AI system from scratch in Python—focusing on latency benchmarks, guardrails, hybrid retrieval, and automated evaluations rather than wrapper tutorials.

## Week 1 System Architecture (Days 1–6)

```text
data/incident_runbook.md
        │
        ▼  [Day 2 & 4: tiktoken o200k_base + Sentence-Aware Chunking]
  Clean Chunks
        │
        ▼  [Day 1 & 5: all-MiniLM-L6-v2 (384-d) + L2 Normalization]
day-05/runbook.faiss (Persisted FAISS IndexFlatIP)
        │
        ▼  [Day 6: Cosine Retrieval + Pre-LLM Confidence Guardrail]
  Top Score >= 0.35? ──(No)──▶ Abstain Immediately ($0 LLM tokens burned)
        │ (Yes)
        ▼  [Day 3 & 6: Gemini 3.5 Flash-Lite + Pydantic Schema Validation]
Grounded Answer with Inline Citations ([INC-101])
