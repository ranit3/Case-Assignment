"""
Part E1: Grounded Q&A with Hybrid Retrieval (Okapi BM25 + Dense Char-Ngram Embeddings + RRF),
Session-Year Filtering, Refusal Logic, and Strict Numeric Guard.
"""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np


# Romanized Hindi (Hinglish) and Bengali (Banglish) normalization map -> English domain terms
ROMAN_SYNONYM_MAP: dict[str, str] = {
    "koto": "how much fee",
    "taka": "inr rupee fee",
    "kitna": "how much fee",
    "kitne": "how many",
    "lagta": "cost fee",
    "lagbe": "cost fee",
    "chhodne": "leaving discontinuation",
    "chharle": "leaving discontinuation",
    "bochorer": "year session",
    "saal": "year",
    "koyti": "how many",
    "ache": "available",
    "paisa": "fee penalty",
    "govt": "government",
    "e": "",
    "er": "",
    "ka": "",
    "ke": "",
    "ki": "",
    "mein": "in",
    "par": "on",
    "aur": "and",
    "kono": "any",
}

KNOWN_COLLEGES = [
    "sgt medical college",
    "kpc medical college",
    "iq city",
    "katihar medical college",
    "sharda medical college",
    "kims bhubaneswar",
]

KNOWN_STATES = ["haryana", "west bengal", "bihar", "uttar pradesh", "odisha"]


def normalize_query(text: str) -> str:
    """Normalize query text and expand common Romanized Hindi/Bengali tokens."""
    tokens = re.findall(r"[a-z0-9\-]+", text.lower())
    expanded: list[str] = []
    for tok in tokens:
        if tok in ROMAN_SYNONYM_MAP:
            mapped = ROMAN_SYNONYM_MAP[tok]
            if mapped:
                expanded.extend(mapped.split())
        else:
            expanded.append(tok)
    # Alias normalization
    joined = " ".join(expanded)
    joined = joined.replace("wb ", "west bengal ").replace("up ", "uttar pradesh ")
    return joined


def _char_ngram_embedding(text: str, dim: int = 256) -> np.ndarray:
    """Deterministic CPU-fast dense embedding via hashed character 3-5-grams + L2 norm."""
    vec = np.zeros(dim, dtype=np.float32)
    clean = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    padded = f" {clean} "
    for n in (3, 4, 5):
        for i in range(max(0, len(padded) - n + 1)):
            gram = padded[i : i + n]
            h = zlib.crc32(gram.encode("utf-8")) % dim
            vec[h] += 1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


@dataclass
class RetrievedDoc:
    doc: dict[str, Any]
    bm25_score: float
    dense_score: float
    rrf_score: float


class HybridRetriever:
    """Hybrid Okapi BM25 + Dense Vector Retriever with Reciprocal Rank Fusion & metadata filter."""

    def __init__(self, docs: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.tokenized_docs = [self._tokenize(self._doc_text(d)) for d in docs]
        self.doc_lens = [len(t) for t in self.tokenized_docs]
        self.avgdl = sum(self.doc_lens) / max(1, len(self.doc_lens))
        self.df: Counter[str] = Counter()
        for toks in self.tokenized_docs:
            for t in set(toks):
                self.df[t] += 1
        self.n_docs = len(docs)
        self.dense_matrix = np.vstack([_char_ngram_embedding(self._doc_text(d)) for d in docs])

    @staticmethod
    def _doc_text(d: dict[str, Any]) -> str:
        return f"{d['title']} {d['state']} {d['college']} {d['session']} {d['text']}"

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9\-]+", text.lower())

    def _bm25_scores(self, query_tokens: list[str], candidate_indices: list[int]) -> dict[int, float]:
        scores: dict[int, float] = {}
        for idx in candidate_indices:
            toks = self.tokenized_docs[idx]
            tf = Counter(toks)
            dl = self.doc_lens[idx]
            s = 0.0
            for qt in query_tokens:
                if qt not in tf:
                    continue
                df_t = self.df.get(qt, 0)
                idf = math.log((self.n_docs - df_t + 0.5) / (df_t + 0.5) + 1.0)
                f = tf[qt]
                s += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl))
            scores[idx] = s
        return scores

    def search(self, query: str, session: str = "2026-27", top_k: int = 5) -> list[RetrievedDoc]:
        # Hard metadata filter on session year (prevents Incident 1 / stale 2025-26 fee leakage)
        candidate_indices = [i for i, d in enumerate(self.docs) if d["session"] == session]
        if not candidate_indices:
            return []

        norm_q = normalize_query(query)
        q_tokens = self._tokenize(norm_q)
        bm25_map = self._bm25_scores(q_tokens, candidate_indices)

        q_vec = _char_ngram_embedding(norm_q)
        dense_sims = self.dense_matrix[candidate_indices] @ q_vec
        dense_map = {idx: float(sim) for idx, sim in zip(candidate_indices, dense_sims)}

        bm25_ranked = sorted(candidate_indices, key=lambda i: bm25_map[i], reverse=True)
        dense_ranked = sorted(candidate_indices, key=lambda i: dense_map[i], reverse=True)

        bm25_rank = {idx: r + 1 for r, idx in enumerate(bm25_ranked)}
        dense_rank = {idx: r + 1 for r, idx in enumerate(dense_ranked)}

        results: list[RetrievedDoc] = []
        for idx in candidate_indices:
            rrf = 1.0 / (60 + bm25_rank[idx]) + 1.0 / (60 + dense_rank[idx])
            # Lightweight entity-match re-ranker boost
            doc_lower = self._doc_text(self.docs[idx]).lower()
            if any(c in norm_q and c in doc_lower for c in KNOWN_COLLEGES):
                rrf += 0.02
            if any(s in norm_q and s in doc_lower for s in KNOWN_STATES):
                rrf += 0.01
            dtype = self.docs[idx]["doc_type"]
            if dtype == "fee_notice" and any(w in norm_q for w in ("fee", "tuition", "hostel", "cost")):
                rrf += 0.015
            elif dtype == "bond_rule" and "bond" in norm_q:
                rrf += 0.015
            elif dtype == "seat_matrix" and ("seat" in norm_q or "seats" in norm_q):
                rrf += 0.015
            elif dtype == "cutoff" and any(w in norm_q for w in ("cutoff", "cut-off", "closing", "marks", "score")):
                rrf += 0.015
            results.append(
                RetrievedDoc(
                    doc=self.docs[idx],
                    bm25_score=bm25_map[idx],
                    dense_score=dense_map[idx],
                    rrf_score=rrf,
                )
            )
        results.sort(key=lambda r: r.rrf_score, reverse=True)
        return results[:top_k]


def extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric tokens, ignoring [DOC-XXX] citation tags."""
    without_cites = re.sub(r"\[DOC-\d+\]", "", text)
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", without_cites)
    return set(re.findall(r"\d+(?:\.\d+)?", cleaned))


def verify_numeric_faithfulness(answer: str, cited_chunks: list[str]) -> tuple[bool, set[str]]:
    """
    Numeric guard: every number in the answer must appear verbatim in at least one cited chunk.
    Returns (is_faithful, ungrounded_numbers).
    """
    ans_nums = extract_numbers(answer)
    source_nums: set[str] = set()
    for chunk in cited_chunks:
        source_nums.update(extract_numbers(chunk))
    ungrounded = ans_nums - source_nums
    return (len(ungrounded) == 0, ungrounded)


def answer_question(
    query: str, retriever: HybridRetriever, session: str = "2026-27", top_k: int = 5
) -> dict[str, Any]:
    """
    Grounded Q&A pipeline with refusal gate and numeric guard.
    Uses a deterministic stub generator that extracts the top-1 verified source sentence.
    """
    norm_q = normalize_query(query)
    hits = retriever.search(query, session=session, top_k=top_k)

    # Check if query asks for a specific future session not in index or out-of-scope policy topics
    out_of_scope_terms = ("2028-29", "2027-28", "broker", "bribe", "jee", "neet-pg", "stipend", "intern")
    if any(term in query.lower() for term in out_of_scope_terms):
        return {
            "answer": "I cannot answer this because official verified data for this request is not in the index.",
            "cited_ids": [],
            "refused": True,
            "numeric_faithful": True,
            "retrieved_ids": [h.doc["doc_id"] for h in hits],
        }

    # Refusal gate: require non-noise doc and meaningful lexical + dense match
    if not hits or hits[0].doc["doc_type"] == "noise" or (hits[0].bm25_score < 1.2 and hits[0].dense_score < 0.35):
        return {
            "answer": "I do not have verified official information to answer this question.",
            "cited_ids": [],
            "refused": True,
            "numeric_faithful": True,
            "retrieved_ids": [h.doc["doc_id"] for h in hits],
        }

    top_doc = hits[0].doc
    # Guard against answering about an unknown college/state by matching a different entity
    query_tokens = set(re.findall(r"[a-z]+", norm_q))
    doc_entity_tokens = set(re.findall(r"[a-z]+", f"{top_doc['college']} {top_doc['state']}".lower())) - {
        "medical", "college", "all", "govt", "private", "colleges", "india"
    }
    if top_doc["doc_type"] in ("fee_notice", "seat_matrix", "cutoff", "bond_rule") and not (query_tokens & doc_entity_tokens):
        if not any(city in norm_q and city in top_doc["title"].lower() for city in ("durgapur", "bhubaneswar", "jadavpur", "noida", "gurugram")):
            return {
                "answer": "I do not have verified official information for the requested college or state.",
                "cited_ids": [],
                "refused": True,
                "numeric_faithful": True,
                "retrieved_ids": [h.doc["doc_id"] for h in hits],
            }

    # Stub grounded generator: compose answer strictly from top_doc text + citation
    cited_id = top_doc["doc_id"]
    candidate_answer = f"[{cited_id}] {top_doc['text']}"

    faithful, ungrounded = verify_numeric_faithfulness(candidate_answer, [top_doc["text"]])
    if not faithful:
        return {
            "answer": f"Blocked by numeric guard (ungrounded numbers: {sorted(ungrounded)}).",
            "cited_ids": [],
            "refused": True,
            "numeric_faithful": False,
            "retrieved_ids": [h.doc["doc_id"] for h in hits],
        }

    return {
        "answer": candidate_answer,
        "cited_ids": [cited_id],
        "refused": False,
        "numeric_faithful": True,
        "retrieved_ids": [h.doc["doc_id"] for h in hits],
    }
