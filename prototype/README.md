# Part E Prototype — Quick Guide

Offline Python prototype for **NEET.info Counsellor Assist** and **Hirrx Match**. Runs on a normal laptop CPU in under 1 second.

## Steps to Run

```bash
pip install numpy
python prototype/run_all.py
```

## What Each File Does

* `rag_qa.py` — Searches college notices by keyword + character similarity, filters by session year (`2026-27`), understands Hinglish/Banglish words (`koto`, `kitna`), and blocks any number not found in the cited notice.
* `eval_qa.py` — Tests 40 questions (English, Hinglish/Banglish, and unanswerable) and prints accuracy scores plus 1 honest failure case (`Q30`).
* `hirrx_match.py` — Ranks 30 doctor resumes against 5 jobs with 2-line reasons and proves maternity leave does not lower scores.
* `tests/test_numeric_guard.py` — 4 unit tests for the number checker and year filter.

## What Is Real vs. Simplified

* **Real:** Keyword search (BM25), year filter, Hinglish/Banglish word map, strict number checker, and bias-free resume scoring.
* **Simplified (for laptop CPU):** Uses lightweight character-pattern vectors instead of a large embedding model, and uses exact text extraction instead of a full LLM.

## With Two More Weeks

1. Plug in `bge-m3` embeddings + `Model M (14B)` on the office RTX 6000 GPU.
2. Add a city-to-college map (Knowledge Graph) so location queries like *"near Puri or Cuttack"* work.
3. Connect scanned PDF reading (OCR) for real state fee notices.
