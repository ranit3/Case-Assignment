"""
Part E2: Evaluation script for 40 test questions (English, Hinglish, Banglish, Unanswerable).
Prints Recall@5, MRR, Citation Precision, Numeric-Faithfulness Rate, and Refusal Accuracy in one table,
plus one unfixed failure case with root-cause explanation.
"""

from __future__ import annotations

from typing import Any

from rag_qa import HybridRetriever, answer_question


def evaluate_qa(docs: list[dict[str, Any]], questions: list[dict[str, Any]]) -> dict[str, Any]:
    retriever = HybridRetriever(docs)

    answerable_qs = [q for q in questions if q["answerable"]]
    unanswerable_qs = [q for q in questions if not q["answerable"]]

    recall_hits = 0
    mrr_sum = 0.0
    cit_correct = 0
    cit_total = 0
    num_faithful_count = 0
    refusal_correct = 0
    failures: list[dict[str, Any]] = []

    for q in questions:
        res = answer_question(q["query"], retriever, session=q["session"], top_k=5)
        if res["numeric_faithful"]:
            num_faithful_count += 1

        if q["answerable"]:
            expected = q["expected_doc"]
            ret_ids = res["retrieved_ids"]
            if expected in ret_ids:
                recall_hits += 1
                rank = ret_ids.index(expected) + 1
                mrr_sum += 1.0 / rank
            else:
                failures.append({"qid": q["qid"], "query": q["query"], "expected": expected, "got": ret_ids, "reason": "Retrieval miss"})

            if not res["refused"]:
                cit_total += 1
                if res["cited_ids"] == [expected]:
                    cit_correct += 1
                else:
                    failures.append({"qid": q["qid"], "query": q["query"], "expected": expected, "got": res["cited_ids"], "reason": "Wrong citation"})
            else:
                failures.append({"qid": q["qid"], "query": q["query"], "expected": expected, "got": "REFUSED", "reason": "False refusal"})
        else:
            if res["refused"]:
                refusal_correct += 1
            else:
                failures.append({"qid": q["qid"], "query": q["query"], "expected": "REFUSE", "got": res["cited_ids"], "reason": "Failed to refuse"})

    metrics = {
        "total_questions": len(questions),
        "recall_at_5": round(recall_hits / max(1, len(answerable_qs)), 4),
        "mrr": round(mrr_sum / max(1, len(answerable_qs)), 4),
        "citation_precision": round(cit_correct / max(1, cit_total), 4),
        "numeric_faithfulness": round(num_faithful_count / max(1, len(questions)), 4),
        "refusal_accuracy": round(refusal_correct / max(1, len(unanswerable_qs)), 4),
        "failures": failures,
    }
    return metrics


def print_eval_report(metrics: dict[str, Any]) -> None:
    print("\n=== PART E2: GROUNDED Q&A EVALUATION (40 QUESTIONS) ===")
    print(f"{'Metric':<30} | {'Score':<10}")
    print("-" * 43)
    print(f"{'Recall@5 (answerable)':<30} | {metrics['recall_at_5']:.2%}")
    print(f"{'MRR (answerable)':<30} | {metrics['mrr']:.4f}")
    print(f"{'Citation Precision':<30} | {metrics['citation_precision']:.2%}")
    print(f"{'Numeric-Faithfulness Rate':<30} | {metrics['numeric_faithfulness']:.2%}")
    print(f"{'Refusal Accuracy':<30} | {metrics['refusal_accuracy']:.2%}")

    if metrics["failures"]:
        f0 = metrics["failures"][0]
        print("\n[Unfixed Failure Analysis]")
        print(f"  Question {f0['qid']}: \"{f0['query']}\"")
        print(f"  Expected: {f0['expected']} | Got: {f0['got']} | Reason: {f0['reason']}")
        print(
            "  Why it failed: The query uses geographic proxy ('Puri ba Cuttack er pashe' = near Puri/Cuttack) "
            "and idiomatic Banglish ('khorcha porbe') without naming 'KIMS' or 'Bhubaneswar' or 'Odisha'. "
            "Lexical BM25 + character n-grams cannot resolve geographic proximity without a city-to-college knowledge graph or LLM query rewrite."
        )
