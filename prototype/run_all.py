"""
Single-command entry point for Part E prototype (E1, E2, E3, E4).
Run: python prototype/run_all.py
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data_gen import write_all_datasets  # noqa: E402
from eval_qa import evaluate_qa, print_eval_report  # noqa: E402
from hirrx_match import compute_fairness_report, rank_resumes_for_job  # noqa: E402
from rag_qa import HybridRetriever, answer_question  # noqa: E402


def main() -> None:
    data_dir = ROOT / "data"
    write_all_datasets(data_dir)

    with open(data_dir / "neet_docs.json", encoding="utf-8") as f:
        docs = json.load(f)
    with open(data_dir / "eval_questions.json", encoding="utf-8") as f:
        questions = json.load(f)
    with open(data_dir / "hirrx_data.json", encoding="utf-8") as f:
        hirrx = json.load(f)

    # 1. Unit tests
    print("=== PART E4: RUNNING UNIT TESTS ===")
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    runner = unittest.TextTestRunner(verbosity=2)
    test_result = runner.run(suite)
    if not test_result.wasSuccessful():
        sys.exit(1)

    # 2. Sample Grounded Q&A (E1)
    print("\n=== PART E1: GROUNDED Q&A DEMO ===")
    retriever = HybridRetriever(docs)
    for sample_q in [
        "Haryana private college mein bond kitna lagta hai 2026-27?",
        "What is the MBBS tuition fee at CMC Vellore for 2026-27?",
    ]:
        out = answer_question(sample_q, retriever, session="2026-27")
        print(f"Q: {sample_q}\nA: {out['answer']}\n")

    # 3. 40-question Evaluation (E2)
    metrics = evaluate_qa(docs, questions)
    print_eval_report(metrics)

    # 4. Hirrx Resume-Job Matcher & Fairness Report (E3)
    print("\n=== PART E3: HIRRX MATCH (JOB-01 TOP 5 + FAIRNESS REPORT) ===")
    job0 = hirrx["jobs"][0]
    ranked = rank_resumes_for_job(hirrx["resumes"], job0)
    print(f"Job: {job0['title']} ({job0['hospital']})")
    for i, cand in enumerate(ranked[:5], 1):
        print(f"  #{i} {cand['cand_id']} ({cand['gender']}, gap={cand['employment_gap_reason']}) | Score={cand['score']:.4f}")
        print(f"  {cand['explanation']}")

    fairness = compute_fairness_report(hirrx["resumes"], hirrx["jobs"], top_k=10)
    print("\nFairness Report (Top-10 across 5 jobs):")
    print(f"  Female top-10 selection rate: {fairness['female_top10_rate']:.2%}")
    print(f"  Male top-10 selection rate:   {fairness['male_top10_rate']:.2%}")
    print(f"  Selection-rate ratio:         {fairness['selection_rate_ratio']:.4f} (passes >=0.80: {fairness['passes_four_fifths_rule']})")
    print(f"  Maternity-gap score delta:    {fairness['maternity_gap_score_diff']} (protected: {fairness['maternity_gap_protected']})")


if __name__ == "__main__":
    main()
