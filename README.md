# CGPRR Private LLM Platform — Case Assignment Prototype & Calculations

This repository contains the working Python prototype (**Part E**) and systems/TCO calculation scripts (**Parts B & F**) for the CGPRR AI Developer case assignment.

## Quickstart (One Command)

```bash
pip install numpy
python prototype/run_all.py
```

This runs:
1. Unit tests for the numeric guard and session-year filter (`prototype/tests/test_numeric_guard.py`)
2. Grounded Q&A demo for NEET.info (`prototype/rag_qa.py`)
3. 40-question evaluation table (`prototype/eval_qa.py`)
4. Hirrx Match resume-job ranking & fairness audit (`prototype/hirrx_match.py`)

See [prototype/README.md](prototype/README.md) for architecture details, what is real vs. stubbed, and next steps.

## Systems & TCO Calculations

```bash
python calculations/compute_case_math.py
```

Outputs CSV appendices in `calculations/` (`part_b1_kv_cache.csv`, `part_b2_traffic.csv`, `part_f1_tco_3yr.csv`).
