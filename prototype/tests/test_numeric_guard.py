"""Unit tests for the numeric guard and session-year isolation (Part E4)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_gen import build_neet_documents  # noqa: E402
from rag_qa import HybridRetriever, answer_question, verify_numeric_faithfulness  # noqa: E402


class TestNumericGuard(unittest.TestCase):
    def test_allows_verbatim_numbers(self) -> None:
        chunk = "Haryana private college bond is INR 1000000 (INR 10 lakh) for 2026-27."
        ans = "[DOC-013] The bond is INR 1000000 (INR 10 lakh) for 2026-27."
        ok, ungrounded = verify_numeric_faithfulness(ans, [chunk])
        self.assertTrue(ok)
        self.assertEqual(ungrounded, set())

    def test_allows_indian_comma_formatting(self) -> None:
        chunk = "Haryana private college bond is INR 1000000."
        ans = "[DOC-013] The bond is INR 10,00,000."
        ok, ungrounded = verify_numeric_faithfulness(ans, [chunk])
        self.assertTrue(ok)
        self.assertEqual(ungrounded, set())

    def test_blocks_hallucinated_number_incident_1(self) -> None:
        # Incident 1: cited Haryana doc says 1000000 (10 lakh), answer claims 500000 (5 lakh)
        cited_chunk = "Haryana private medical college discontinuation bond is INR 1000000 (INR 10 lakh)."
        bad_ans = "[DOC-013] The Haryana bond is INR 500000 (5 lakh)."
        ok, ungrounded = verify_numeric_faithfulness(bad_ans, [cited_chunk])
        self.assertFalse(ok)
        self.assertIn("500000", ungrounded)
        self.assertIn("5", ungrounded)

    def test_session_filter_blocks_superseded_fee(self) -> None:
        docs = build_neet_documents()
        retriever = HybridRetriever(docs)
        res = answer_question("What is SGT Medical College MBBS fee?", retriever, session="2026-27")
        self.assertFalse(res["refused"])
        self.assertEqual(res["cited_ids"], ["DOC-002"])
        self.assertIn("1950000", res["answer"])
        self.assertNotIn("1800000", res["answer"])


if __name__ == "__main__":
    unittest.main()
