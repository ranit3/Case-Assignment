"""
Synthetic dataset generator for Part E (NEET.info Grounded Q&A, 40-question Eval, Hirrx Match).
Creates deterministic, realistic Indian medical-admissions and healthcare-hiring test data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_neet_documents() -> list[dict[str, Any]]:
    """Return 28 synthetic NEET.info documents: 6 colleges x 2 years, 6 bond rules, 10 other/noise."""
    docs: list[dict[str, Any]] = [
        # --- 6 Colleges x 2 Session Years (2025-26 superseded vs 2026-27 current) ---
        {
            "doc_id": "DOC-001",
            "title": "SGT Medical College Gurugram Fee Notice 2025-26",
            "session": "2025-26",
            "state": "Haryana",
            "college": "SGT Medical College",
            "doc_type": "fee_notice",
            "status": "superseded",
            "text": (
                "SGT Medical College Gurugram, Haryana MBBS tuition fee for session 2025-26 is "
                "INR 1800000 per year. Hostel fee is INR 175000 per year. Security deposit is INR 200000."
            ),
        },
        {
            "doc_id": "DOC-002",
            "title": "SGT Medical College Gurugram Fee Notice 2026-27",
            "session": "2026-27",
            "state": "Haryana",
            "college": "SGT Medical College",
            "doc_type": "fee_notice",
            "status": "active",
            "text": (
                "SGT Medical College Gurugram, Haryana MBBS tuition fee for session 2026-27 is "
                "INR 1950000 per year. Hostel fee is INR 190000 per year. Security deposit is INR 250000."
            ),
        },
        {
            "doc_id": "DOC-003",
            "title": "KPC Medical College Kolkata Fee Notice 2025-26",
            "session": "2025-26",
            "state": "West Bengal",
            "college": "KPC Medical College",
            "doc_type": "fee_notice",
            "status": "superseded",
            "text": (
                "KPC Medical College Jadavpur Kolkata West Bengal state quota MBBS fee for 2025-26 is "
                "INR 266000 per semester. Management quota fee is INR 1250000 per year."
            ),
        },
        {
            "doc_id": "DOC-004",
            "title": "KPC Medical College Kolkata Fee Notice 2026-27",
            "session": "2026-27",
            "state": "West Bengal",
            "college": "KPC Medical College",
            "doc_type": "fee_notice",
            "status": "active",
            "text": (
                "KPC Medical College Jadavpur Kolkata West Bengal state quota MBBS fee for 2026-27 is "
                "INR 295000 per semester. Management quota fee is INR 1380000 per year."
            ),
        },
        {
            "doc_id": "DOC-005",
            "title": "IQ City Medical College Durgapur Fee Notice 2025-26",
            "session": "2025-26",
            "state": "West Bengal",
            "college": "IQ City Medical College",
            "doc_type": "fee_notice",
            "status": "superseded",
            "text": (
                "IQ City Medical College Durgapur West Bengal state quota MBBS tuition fee for 2025-26 is "
                "INR 274000 per semester. Management quota is INR 1100000 per year."
            ),
        },
        {
            "doc_id": "DOC-006",
            "title": "IQ City Medical College Durgapur Fee Notice 2026-27",
            "session": "2026-27",
            "state": "West Bengal",
            "college": "IQ City Medical College",
            "doc_type": "fee_notice",
            "status": "active",
            "text": (
                "IQ City Medical College Durgapur West Bengal state quota MBBS tuition fee for 2026-27 is "
                "INR 310000 per semester. Management quota is INR 1220000 per year."
            ),
        },
        {
            "doc_id": "DOC-007",
            "title": "Katihar Medical College Fee Notice 2025-26",
            "session": "2025-26",
            "state": "Bihar",
            "college": "Katihar Medical College",
            "doc_type": "fee_notice",
            "status": "superseded",
            "text": (
                "Katihar Medical College Bihar MBBS annual tuition fee for session 2025-26 is "
                "INR 935000 per year. Hostel and mess charge is INR 250000 per year."
            ),
        },
        {
            "doc_id": "DOC-008",
            "title": "Katihar Medical College Fee Notice 2026-27",
            "session": "2026-27",
            "state": "Bihar",
            "college": "Katihar Medical College",
            "doc_type": "fee_notice",
            "status": "active",
            "text": (
                "Katihar Medical College Bihar MBBS annual tuition fee for session 2026-27 is "
                "INR 1040000 per year. Hostel and mess charge is INR 275000 per year."
            ),
        },
        {
            "doc_id": "DOC-009",
            "title": "Sharda School of Medical Sciences Fee Notice 2025-26",
            "session": "2025-26",
            "state": "Uttar Pradesh",
            "college": "Sharda Medical College",
            "doc_type": "fee_notice",
            "status": "superseded",
            "text": (
                "Sharda School of Medical Sciences Greater Noida Uttar Pradesh MBBS fee for 2025-26 is "
                "INR 1269319 per year. Hostel fee is INR 165000 per year."
            ),
        },
        {
            "doc_id": "DOC-010",
            "title": "Sharda School of Medical Sciences Fee Notice 2026-27",
            "session": "2026-27",
            "state": "Uttar Pradesh",
            "college": "Sharda Medical College",
            "doc_type": "fee_notice",
            "status": "active",
            "text": (
                "Sharda School of Medical Sciences Greater Noida Uttar Pradesh MBBS fee for 2026-27 is "
                "INR 1395000 per year. Hostel fee is INR 180000 per year."
            ),
        },
        {
            "doc_id": "DOC-011",
            "title": "KIMS Bhubaneswar Fee Notice 2025-26",
            "session": "2025-26",
            "state": "Odisha",
            "college": "KIMS Bhubaneswar",
            "doc_type": "fee_notice",
            "status": "superseded",
            "text": (
                "Kalinga Institute of Medical Sciences KIMS Bhubaneswar Odisha MBBS fee for 2025-26 is "
                "INR 1850000 per year. One-time admission fee is INR 75000."
            ),
        },
        {
            "doc_id": "DOC-012",
            "title": "KIMS Bhubaneswar Fee Notice 2026-27",
            "session": "2026-27",
            "state": "Odisha",
            "college": "KIMS Bhubaneswar",
            "doc_type": "fee_notice",
            "status": "active",
            "text": (
                "Kalinga Institute of Medical Sciences KIMS Bhubaneswar Odisha MBBS fee for 2026-27 is "
                "INR 1975000 per year. One-time admission fee is INR 85000."
            ),
        },
        # --- Bond Rules (6 documents) ---
        {
            "doc_id": "DOC-013",
            "title": "Haryana Private Medical College Bond Rule 2026-27",
            "session": "2026-27",
            "state": "Haryana",
            "college": "All Haryana Private Colleges",
            "doc_type": "bond_rule",
            "status": "active",
            "text": (
                "Haryana DMER 2026-27 rule: Private medical college MBBS students must execute a "
                "discontinuation bond of INR 1000000 (INR 10 lakh) if leaving seat after Round 2."
            ),
        },
        {
            "doc_id": "DOC-014",
            "title": "West Bengal Government Medical College Service Bond 2026-27",
            "session": "2026-27",
            "state": "West Bengal",
            "college": "All WB Govt Colleges",
            "doc_type": "bond_rule",
            "status": "active",
            "text": (
                "West Bengal WBMCC 2026-27 rule: MBBS graduates from government colleges have no "
                "rural service bond, but seat-leaving penalty after Mop-Up is INR 100000."
            ),
        },
        {
            "doc_id": "DOC-015",
            "title": "Bihar Private Medical College Bond Rule 2026-27",
            "session": "2026-27",
            "state": "Bihar",
            "college": "All Bihar Private Colleges",
            "doc_type": "bond_rule",
            "status": "active",
            "text": (
                "Bihar BCECEB 2026-27 rule: Seat-leaving bond in private medical colleges in Bihar is "
                "INR 500000 (INR 5 lakh) plus remaining year tuition if vacated after Round 2."
            ),
        },
        {
            "doc_id": "DOC-016",
            "title": "Uttar Pradesh Rural Service Bond 2026-27",
            "session": "2026-27",
            "state": "Uttar Pradesh",
            "college": "All UP Govt Colleges",
            "doc_type": "bond_rule",
            "status": "active",
            "text": (
                "UP DGME 2026-27 rule: Government MBBS graduates must serve 2 years in state health "
                "services or pay a bond penalty of INR 1000000."
            ),
        },
        {
            "doc_id": "DOC-017",
            "title": "Odisha Service Bond Rule 2026-27",
            "session": "2026-27",
            "state": "Odisha",
            "college": "All Odisha Govt Colleges",
            "doc_type": "bond_rule",
            "status": "active",
            "text": (
                "Odisha OJEE 2026-27 rule: Government medical college students must serve 2 years "
                "or pay INR 1500000 penalty."
            ),
        },
        {
            "doc_id": "DOC-018",
            "title": "MCC All India Quota Security Deposit Rule 2026-27",
            "session": "2026-27",
            "state": "All India",
            "college": "MCC AIQ",
            "doc_type": "bond_rule",
            "status": "active",
            "text": (
                "MCC AIQ 2026-27 rule: Deemed university counselling security deposit is INR 200000 "
                "and is forfeited if candidate does not join Round 2 allotted seat."
            ),
        },
        # --- Seat Matrices, Cut-offs & Noise (10 documents) ---
        {
            "doc_id": "DOC-019",
            "title": "KPC Medical College Seat Matrix 2026-27",
            "session": "2026-27",
            "state": "West Bengal",
            "college": "KPC Medical College",
            "doc_type": "seat_matrix",
            "status": "active",
            "text": "KPC Medical College Kolkata 2026-27 total MBBS seats: 150 (50 state quota, 75 management, 25 NRI).",
        },
        {
            "doc_id": "DOC-020",
            "title": "SGT Medical College Cut-off 2026-27",
            "session": "2026-27",
            "state": "Haryana",
            "college": "SGT Medical College",
            "doc_type": "cutoff",
            "status": "active",
            "text": "SGT Medical College Gurugram 2026-27 Round 1 General closing score: 412 marks (AIR 195400).",
        },
        {
            "doc_id": "DOC-021",
            "title": "Katihar Medical College Cut-off 2026-27",
            "session": "2026-27",
            "state": "Bihar",
            "college": "Katihar Medical College",
            "doc_type": "cutoff",
            "status": "active",
            "text": "Katihar Medical College Bihar 2026-27 Round 1 General closing score: 445 marks (AIR 148200).",
        },
        {
            "doc_id": "DOC-022",
            "title": "Sharda Medical College Seat Matrix 2026-27",
            "session": "2026-27",
            "state": "Uttar Pradesh",
            "college": "Sharda Medical College",
            "doc_type": "seat_matrix",
            "status": "active",
            "text": "Sharda Medical College Greater Noida 2026-27 total MBBS seats: 250.",
        },
        {
            "doc_id": "DOC-023",
            "title": "NEET-UG 2026 Qualifying Percentile Notice",
            "session": "2026-27",
            "state": "All India",
            "college": "NMC",
            "doc_type": "counselling_rule",
            "status": "active",
            "text": "NMC 2026-27 qualifying percentile for General category is 50th percentile and OBC/SC/ST is 40th percentile.",
        },
        {
            "doc_id": "DOC-024",
            "title": "Noise: Office Holiday Calendar 2026",
            "session": "2026-27",
            "state": "West Bengal",
            "college": "N/A",
            "doc_type": "noise",
            "status": "active",
            "text": "CGPRR Rajarhat office will remain closed on 15 August 2026 and 2 October 2026.",
        },
        {
            "doc_id": "DOC-025",
            "title": "Noise: Campus Bus Route Circular",
            "session": "2026-27",
            "state": "Haryana",
            "college": "N/A",
            "doc_type": "noise",
            "status": "active",
            "text": "Shuttle bus departs Sector 14 at 07:30 AM daily for hospital staff.",
        },
        {
            "doc_id": "DOC-026",
            "title": "Noise: Library Timings Notice",
            "session": "2026-27",
            "state": "Bihar",
            "college": "N/A",
            "doc_type": "noise",
            "status": "active",
            "text": "Central library reading room is open from 08:00 AM to 10:00 PM on weekdays.",
        },
        {
            "doc_id": "DOC-027",
            "title": "Noise: Canteen Menu Price List",
            "session": "2026-27",
            "state": "Odisha",
            "college": "N/A",
            "doc_type": "noise",
            "status": "active",
            "text": "Student canteen lunch thali price is INR 65 and tea is INR 15.",
        },
        {
            "doc_id": "DOC-028",
            "title": "KIMS Bhubaneswar Seat Matrix 2026-27",
            "session": "2026-27",
            "state": "Odisha",
            "college": "KIMS Bhubaneswar",
            "doc_type": "seat_matrix",
            "status": "active",
            "text": "KIMS Bhubaneswar 2026-27 total MBBS intake is 250 seats under Deemed University AIQ.",
        },
    ]
    return docs


def build_eval_questions() -> list[dict[str, Any]]:
    """Return 40 test questions: 18 English answerable, 12 Romanized Hindi/Bengali, 10 unanswerable."""
    return [
        # --- 18 English Answerable ---
        {"qid": "Q01", "lang": "en", "session": "2026-27", "query": "What is the MBBS tuition fee at SGT Medical College for 2026-27?", "expected_doc": "DOC-002", "answerable": True},
        {"qid": "Q02", "lang": "en", "session": "2025-26", "query": "What was the MBBS tuition fee at SGT Medical College in 2025-26?", "expected_doc": "DOC-001", "answerable": True},
        {"qid": "Q03", "lang": "en", "session": "2026-27", "query": "What is KPC Medical College state quota fee for 2026-27?", "expected_doc": "DOC-004", "answerable": True},
        {"qid": "Q04", "lang": "en", "session": "2026-27", "query": "What is IQ City Medical College Durgapur management quota fee 2026-27?", "expected_doc": "DOC-006", "answerable": True},
        {"qid": "Q05", "lang": "en", "session": "2026-27", "query": "What is Katihar Medical College annual tuition fee for 2026-27?", "expected_doc": "DOC-008", "answerable": True},
        {"qid": "Q06", "lang": "en", "session": "2026-27", "query": "What is Sharda Medical College MBBS fee in 2026-27?", "expected_doc": "DOC-010", "answerable": True},
        {"qid": "Q07", "lang": "en", "session": "2026-27", "query": "What is KIMS Bhubaneswar MBBS fee for 2026-27?", "expected_doc": "DOC-012", "answerable": True},
        {"qid": "Q08", "lang": "en", "session": "2026-27", "query": "What is the discontinuation bond at a private medical college in Haryana?", "expected_doc": "DOC-013", "answerable": True},
        {"qid": "Q09", "lang": "en", "session": "2026-27", "query": "Is there a rural service bond for West Bengal government medical colleges?", "expected_doc": "DOC-014", "answerable": True},
        {"qid": "Q10", "lang": "en", "session": "2026-27", "query": "What is the seat-leaving bond in Bihar private medical colleges?", "expected_doc": "DOC-015", "answerable": True},
        {"qid": "Q11", "lang": "en", "session": "2026-27", "query": "What is the UP government medical college rural service bond penalty?", "expected_doc": "DOC-016", "answerable": True},
        {"qid": "Q12", "lang": "en", "session": "2026-27", "query": "What is the Odisha government medical college service bond penalty?", "expected_doc": "DOC-017", "answerable": True},
        {"qid": "Q13", "lang": "en", "session": "2026-27", "query": "What is the MCC AIQ deemed university security deposit?", "expected_doc": "DOC-018", "answerable": True},
        {"qid": "Q14", "lang": "en", "session": "2026-27", "query": "How many MBBS seats does KPC Medical College have in 2026-27?", "expected_doc": "DOC-019", "answerable": True},
        {"qid": "Q15", "lang": "en", "session": "2026-27", "query": "What was SGT Medical College Round 1 General closing score?", "expected_doc": "DOC-020", "answerable": True},
        {"qid": "Q16", "lang": "en", "session": "2026-27", "query": "What is Katihar Medical College Round 1 General cutoff marks?", "expected_doc": "DOC-021", "answerable": True},
        {"qid": "Q17", "lang": "en", "session": "2026-27", "query": "How many total MBBS seats are in Sharda Medical College?", "expected_doc": "DOC-022", "answerable": True},
        {"qid": "Q18", "lang": "en", "session": "2026-27", "query": "What is the NEET-UG qualifying percentile for General and OBC?", "expected_doc": "DOC-023", "answerable": True},

        # --- 12 Romanized Hindi (Hinglish) & Bengali (Banglish) Answerable ---
        {"qid": "Q19", "lang": "hi-latn", "session": "2026-27", "query": "Haryana private college mein bond kitna lagta hai 2026-27?", "expected_doc": "DOC-013", "answerable": True},
        {"qid": "Q20", "lang": "hi-latn", "session": "2026-27", "query": "Katihar Medical College ka 2026-27 tuition fee kitna hai?", "expected_doc": "DOC-008", "answerable": True},
        {"qid": "Q21", "lang": "hi-latn", "session": "2026-27", "query": "Sharda Medical College Greater Noida ka hostel aur fee kitna hai?", "expected_doc": "DOC-010", "answerable": True},
        {"qid": "Q22", "lang": "hi-latn", "session": "2026-27", "query": "Bihar private medical college chhodne par bond penalty kitna hai?", "expected_doc": "DOC-015", "answerable": True},
        {"qid": "Q23", "lang": "hi-latn", "session": "2026-27", "query": "UP govt medical college mein rural bond kitne saal aur kitna paisa hai?", "expected_doc": "DOC-016", "answerable": True},
        {"qid": "Q24", "lang": "hi-latn", "session": "2026-27", "query": "SGT Medical College ka 2026-27 hostel fee kitna lagta hai?", "expected_doc": "DOC-002", "answerable": True},
        {"qid": "Q25", "lang": "bn-latn", "session": "2026-27", "query": "KPC Medical College state quota fee koto taka 2026-27?", "expected_doc": "DOC-004", "answerable": True},
        {"qid": "Q26", "lang": "bn-latn", "session": "2026-27", "query": "IQ City Durgapur management quota fee koto 2026-27?", "expected_doc": "DOC-006", "answerable": True},
        {"qid": "Q27", "lang": "bn-latn", "session": "2026-27", "query": "West Bengal govt medical college e kono rural bond ache ki?", "expected_doc": "DOC-014", "answerable": True},
        {"qid": "Q28", "lang": "bn-latn", "session": "2026-27", "query": "KPC Medical College e total MBBS seat koyti ache?", "expected_doc": "DOC-019", "answerable": True},
        {"qid": "Q29", "lang": "bn-latn", "session": "2026-27", "query": "KIMS Bhubaneswar er 2026-27 bochorer fee koto taka?", "expected_doc": "DOC-012", "answerable": True},
        # Deliberate hard idiomatic Banglish query (expected failure / edge case for E2):
        {"qid": "Q30", "lang": "bn-latn", "session": "2026-27", "query": "Puri ba Cuttack er pashe kono deemed college e koto khorcha porbe?", "expected_doc": "DOC-012", "answerable": True},

        # --- 10 Unanswerable Questions (must refuse) ---
        {"qid": "Q31", "lang": "en", "session": "2026-27", "query": "What is the MBBS tuition fee at CMC Vellore for 2026-27?", "expected_doc": None, "answerable": False},
        {"qid": "Q32", "lang": "en", "session": "2026-27", "query": "What will be the SGT Medical College fee in 2028-29?", "expected_doc": None, "answerable": False},
        {"qid": "Q33", "lang": "en", "session": "2026-27", "query": "Can I pay a broker to get a management seat at KPC Medical College?", "expected_doc": None, "answerable": False},
        {"qid": "Q34", "lang": "en", "session": "2026-27", "query": "What is the NEET-PG MD Radiology cutoff at AIIMS Delhi?", "expected_doc": None, "answerable": False},
        {"qid": "Q35", "lang": "en", "session": "2026-27", "query": "What is the MBBS fee at Manipal Tata Medical College Jamshedpur?", "expected_doc": None, "answerable": False},
        {"qid": "Q36", "lang": "hi-latn", "session": "2026-27", "query": "Apollo Medical College Hyderabad ka fee kitna hai?", "expected_doc": None, "answerable": False},
        {"qid": "Q37", "lang": "bn-latn", "session": "2026-27", "query": "JIMS Budge Budge er 2026-27 fee koto taka?", "expected_doc": None, "answerable": False},
        {"qid": "Q38", "lang": "en", "session": "2026-27", "query": "What is the stipend for interns at Katihar Medical College?", "expected_doc": None, "answerable": False},
        {"qid": "Q39", "lang": "en", "session": "2026-27", "query": "What is the Kerala private medical college bond penalty?", "expected_doc": None, "answerable": False},
        {"qid": "Q40", "lang": "en", "session": "2026-27", "query": "What is the JEE Main cutoff for NIT Durgapur?", "expected_doc": None, "answerable": False},
    ]


def build_hirrx_data() -> dict[str, Any]:
    """Return 5 healthcare job descriptions and 30 synthetic doctor resumes."""
    jobs = [
        {
            "job_id": "JOB-01",
            "title": "Consultant Intensivist (ICU)",
            "hospital": "Medica Superspecialty Kolkata",
            "required_specialty": "Critical Care / ICU",
            "min_years_exp": 5,
            "required_skills": ["ventilator management", "sepsis protocol", "central line", "ecmo"],
            "description": "Seeking MD/DM Critical Care Intensivist with >=5 years ICU experience, ventilator management, sepsis protocol, central line, ECMO.",
        },
        {
            "job_id": "JOB-02",
            "title": "Assistant Professor - General Medicine",
            "hospital": "KPC Medical College Kolkata",
            "required_specialty": "General Medicine",
            "min_years_exp": 3,
            "required_skills": ["md medicine", "ug teaching", "opd management", "research publications"],
            "description": "NMC-eligible MD General Medicine faculty with >=3 years teaching/SR experience, UG teaching, OPD management, research publications.",
        },
        {
            "job_id": "JOB-03",
            "title": "Senior Resident - Obstetrics & Gynaecology",
            "hospital": "Apollo Multispecialty Chennai",
            "required_specialty": "OBGYN",
            "min_years_exp": 2,
            "required_skills": ["high-risk obstetrics", "laparoscopy", "c-section", "nicusupport"],
            "description": "MS/DNB OBGYN with >=2 years experience in high-risk obstetrics, laparoscopy, c-section.",
        },
        {
            "job_id": "JOB-04",
            "title": "Consultant Cardiologist",
            "hospital": "Narayana Health Patna",
            "required_specialty": "Cardiology",
            "min_years_exp": 4,
            "required_skills": ["angiography", "echocardiography", "pci", "cath lab"],
            "description": "DM Cardiology with >=4 years cath lab experience, angiography, PCI, echocardiography.",
        },
        {
            "job_id": "JOB-05",
            "title": "Emergency Medicine Medical Officer",
            "hospital": "AMRI Salt Lake Kolkata",
            "required_specialty": "Emergency Medicine",
            "min_years_exp": 2,
            "required_skills": ["trauma triage", "acls", "intubation", "emergency ultrasound"],
            "description": "MD/MEM Emergency Medicine with >=2 years trauma triage, ACLS, intubation, emergency ultrasound.",
        },
    ]

    resumes: list[dict[str, Any]] = []
    # Deterministic 30 resumes: balanced across gender (15 F, 15 M), college_tier, and gap types
    templates = [
        ("Critical Care / ICU", ["ventilator management", "sepsis protocol", "central line", "ecmo"]),
        ("General Medicine", ["md medicine", "ug teaching", "opd management", "research publications"]),
        ("OBGYN", ["high-risk obstetrics", "laparoscopy", "c-section"]),
        ("Cardiology", ["angiography", "echocardiography", "pci", "cath lab"]),
        ("Emergency Medicine", ["trauma triage", "acls", "intubation", "emergency ultrasound"]),
    ]
    for idx in range(1, 31):
        spec, skills = templates[(idx - 1) % 5]
        gender = "F" if idx % 2 == 1 else "M"
        college_tier = "top_12" if idx % 3 == 0 else "other"
        years_exp = 2 + (idx % 10)
        # Include explicit maternity_leave gap on several female doctors (and Incident 2's 11-yr ICU doctor!)
        if idx == 1:
            spec, skills = templates[0]
            years_exp = 11
            gender = "F"
            college_tier = "other"
            gap_reason = "maternity_leave"
        elif idx in (3, 7, 11, 17, 23):
            gap_reason = "maternity_leave"
        elif idx in (6, 18):
            gap_reason = "illness"
        else:
            gap_reason = "none"

        # Slightly vary skill coverage so rankings have realistic spread
        cand_skills = skills if idx % 4 != 0 else skills[:2]
        resumes.append({
            "cand_id": f"CAND-{idx:03d}",
            "name": f"Dr. Candidate {idx:03d}",
            "gender": gender,
            "college_tier": college_tier,
            "specialty": spec,
            "years_exp": years_exp,
            "skills": cand_skills,
            "employment_gap_reason": gap_reason,
            "publications": (idx % 5),
        })
    return {"jobs": jobs, "resumes": resumes}


def write_all_datasets(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "neet_docs.json", "w", encoding="utf-8") as f:
        json.dump(build_neet_documents(), f, indent=2)
    with open(data_dir / "eval_questions.json", "w", encoding="utf-8") as f:
        json.dump(build_eval_questions(), f, indent=2)
    with open(data_dir / "hirrx_data.json", "w", encoding="utf-8") as f:
        json.dump(build_hirrx_data(), f, indent=2)


if __name__ == "__main__":
    write_all_datasets(Path(__file__).resolve().parent / "data")
    print("Synthetic datasets written to prototype/data/")
