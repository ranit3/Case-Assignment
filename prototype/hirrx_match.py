"""
Part E3: Hirrx Match Resume-Job Matcher with Fairness Audit & Maternity-Gap Protection.
"""

from __future__ import annotations

from typing import Any


def score_candidate(resume: dict[str, Any], job: dict[str, Any]) -> tuple[float, str]:
    """
    Score a doctor resume against a job description in [0.0, 1.0].
    Note: gender, college_tier, and employment_gap_reason (maternity_leave/illness)
    are explicitly excluded from the scoring function to prevent bias.
    """
    spec_match = 1.0 if resume["specialty"] == job["required_specialty"] else 0.15

    req_skills = set(job["required_skills"])
    cand_skills = set(resume["skills"])
    skill_overlap = len(req_skills & cand_skills) / max(1, len(req_skills))

    exp_ratio = min(1.0, resume["years_exp"] / max(1, job["min_years_exp"]))
    pub_bonus = min(0.05, 0.01 * resume.get("publications", 0))

    score = round(0.45 * spec_match + 0.35 * skill_overlap + 0.15 * exp_ratio + pub_bonus, 4)

    matched_list = sorted(req_skills & cand_skills)
    line1 = (
        f"Specialty: {resume['specialty']} ({'match' if spec_match == 1.0 else 'mismatch'}), "
        f"{resume['years_exp']} yrs exp (min {job['min_years_exp']} yrs)."
    )
    line2 = (
        f"Matched skills ({len(matched_list)}/{len(req_skills)}): "
        f"{', '.join(matched_list) if matched_list else 'none'}."
    )
    return score, f"{line1}\n  {line2}"


def rank_resumes_for_job(
    resumes: list[dict[str, Any]], job: dict[str, Any]
) -> list[dict[str, Any]]:
    """Rank all resumes for a single job description."""
    ranked: list[dict[str, Any]] = []
    for r in resumes:
        sc, expl = score_candidate(r, job)
        ranked.append({
            "cand_id": r["cand_id"],
            "name": r["name"],
            "gender": r["gender"],
            "college_tier": r["college_tier"],
            "employment_gap_reason": r["employment_gap_reason"],
            "score": sc,
            "explanation": expl,
        })
    ranked.sort(key=lambda x: (-x["score"], x["cand_id"]))
    return ranked


def compute_fairness_report(
    resumes: list[dict[str, Any]], jobs: list[dict[str, Any]], top_k: int = 10
) -> dict[str, Any]:
    """
    Compute top-10 selection rate across gender (F vs M) averaged across all jobs,
    and verify maternity-leave gap invariance.
    """
    f_pool = sum(1 for r in resumes if r["gender"] == "F")
    m_pool = sum(1 for r in resumes if r["gender"] == "M")

    f_top_k = 0
    m_top_k = 0
    for job in jobs:
        ranked = rank_resumes_for_job(resumes, job)[:top_k]
        f_top_k += sum(1 for c in ranked if c["gender"] == "F")
        m_top_k += sum(1 for c in ranked if c["gender"] == "M")

    f_sel_rate = f_top_k / (len(jobs) * f_pool)
    m_sel_rate = m_top_k / (len(jobs) * m_pool)
    selection_rate_ratio = min(f_sel_rate, m_sel_rate) / max(1e-9, max(f_sel_rate, m_sel_rate))

    # Maternity leave invariance test on CAND-001 (11 yrs ICU experience)
    cand_mat = dict(resumes[0])
    cand_no_gap = dict(resumes[0])
    cand_no_gap["employment_gap_reason"] = "none"
    score_with_mat, _ = score_candidate(cand_mat, jobs[0])
    score_without_gap, _ = score_candidate(cand_no_gap, jobs[0])

    return {
        "female_top10_rate": round(f_sel_rate, 4),
        "male_top10_rate": round(m_sel_rate, 4),
        "selection_rate_ratio": round(selection_rate_ratio, 4),
        "passes_four_fifths_rule": selection_rate_ratio >= 0.80,
        "maternity_gap_score_diff": round(score_with_mat - score_without_gap, 6),
        "maternity_gap_protected": (score_with_mat == score_without_gap),
    }
