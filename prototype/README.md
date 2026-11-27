# CGPRR Private LLM Platform — Part E Prototype

A lightweight, CPU-only Python prototype for **NEET.info Counsellor Assist** (grounded hybrid RAG with strict numeric guard) and **Hirrx Match** (resume-job ranking with fairness and maternity-gap protection). Zero paid APIs; runs offline.

## Quickstart (One Command)

```bash
pip install numpy
python prototype/run_all.py
```

This single command:
1. Generates synthetic datasets in `prototype/data/` (`neet_docs.json` with 28 docs, `eval_questions.json` with 40 questions, `hirrx_data.json` with 30 resumes & 5 jobs).
2. Runs unit tests (`prototype/tests/test_numeric_guard.py`).
3. Runs sample Grounded Q&A queries (Hinglish + unanswerable refusal).
4. Evaluates all 40 questions and prints Recall@5, MRR, Citation Precision, Numeric-Faithfulness Rate, Refusal Accuracy, and one unfixed failure analysis.
5. Runs Hirrx Match on 30 doctor resumes x 5 jobs, printing top-5 ranked candidates, two-line explanations, and the gender/maternity-gap fairness report.

## What Is Real vs. What Is Stubbed

* **Real:**
  * Okapi BM25 retriever, Reciprocal Rank Fusion (RRF), entity-match re-ranker, and hard `session` metadata filtering (`2025-26` vs `2026-27`).
  * Romanized Hindi/Bengali synonym normalizer (`koto`, `kitna`, `taka`, `bochorer`, etc.).
  * Regex-based **Numeric Guard** (`verify_numeric_faithfulness`) that blocks any number not present in the cited source chunk (including Indian comma normalization).
  * Deterministic, bias-free Hirrx scoring function, 4/5ths-rule fairness audit, and maternity-gap invariance check.
* **Stubbed:**
  * **Dense embeddings:** Uses deterministic character 3–5-gram hashed vectors (`numpy`) instead of a 560M `bge-m3` model so it runs in <1s on any laptop CPU without downloading weights.
  * **LLM generator:** Uses a deterministic grounded extractive template (`[DOC-ID] <source text>`) instead of a 14B/32B open-weight LLM.

## With Two More Weeks

1. Replace the hashed n-gram vectors with `BAAI/bge-m3` + `bge-reranker-large` via `vLLM` / `sentence-transformers` on the RTX 6000.
2. Add an Indic-to-English transliteration/query-rewriter (`IndicXlit` or Model S 8B) to resolve geographic proxy queries like Q30.
3. Build a PyMuPDF + PaddleOCR table-extraction pipeline for scanned state fee gazettes and wire the DPDP erasure tombstone job into Qdrant/Milvus.
