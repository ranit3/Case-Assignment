# CGPRR AI Case Assignment — Prototype & Calculations

A simple, offline Python prototype and cost/capacity calculator for **NEET.info** (college fee & bond Q&A) and **Hirrx** (fair doctor-to-job matching). Runs on any laptop CPU with no paid APIs.

## How to Run (One Command)

```bash
pip install numpy
python prototype/run_all.py
```

This single command automatically:
1. Creates the sample test data (28 college notices, 40 test questions, 30 doctor resumes, 5 jobs).
2. Runs 4 safety tests (making sure wrong numbers and old 2025-26 fees are blocked).
3. Answers sample Hinglish and unanswerable questions with citations.
4. Scores all 40 test questions and prints a summary table.
5. Ranks doctor resumes for a job and checks that women and maternity-leave gaps are treated fairly.

## Cost & Hardware Math

```bash
python calculations/compute_case_math.py
```

Calculates GPU memory, peak-hour traffic, overnight batch time, and 3-year INR costs (saved in `calculations/`).

See [prototype/README.md](prototype/README.md) for what is real vs. simplified in the prototype.
