"""
Systems arithmetic and 3-year TCO calculator for the CGPRR Private LLM Platform case.
Generates exact, reproducible numbers for Parts B and F and exports CSV appendices.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path


def kv_cache_bytes_per_token(
    n_layers: int, n_kv_heads: int, head_dim: int, kv_bits: int
) -> int:
    """Compute KV-cache memory in bytes per token: 2 * layers * kv_heads * head_dim * (bits/8)."""
    return 2 * n_layers * n_kv_heads * head_dim * (kv_bits // 8)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PART B1: KV-CACHE & CONCURRENCY ON 48 GB VRAM
    # =========================================================================
    vram_total_gb = 48.0
    runtime_overhead_gb = 0.10 * vram_total_gb  # 4.8 GB
    seq_len = 3500

    models = {
        "Model S (8B)": {"layers": 32, "kv_heads": 8, "head_dim": 128, "w4_gb": 5.2, "decode_1s": 118, "quality": 0.61},
        "Model M (14B)": {"layers": 40, "kv_heads": 8, "head_dim": 128, "w4_gb": 8.9, "decode_1s": 74, "quality": 0.72},
        "Model L (32B)": {"layers": 64, "kv_heads": 8, "head_dim": 128, "w4_gb": 19.0, "decode_1s": 36, "quality": 0.81},
        "Model XL (70B)": {"layers": 80, "kv_heads": 8, "head_dim": 128, "w4_gb": 40.5, "decode_1s": 15, "quality": 0.84},
    }

    b1_rows = []
    print("=== PART B1: KV-CACHE & CONCURRENCY (48 GB VRAM, 10% overhead = 4.8 GB, seq=3500) ===")
    for name, m in models.items():
        avail_gb = vram_total_gb - m["w4_gb"] - runtime_overhead_gb
        for kv_bits in (16, 8):
            b_per_tok = kv_cache_bytes_per_token(m["layers"], m["kv_heads"], m["head_dim"], kv_bits)
            kib_per_tok = b_per_tok / 1024.0
            seq_gb_dec = (b_per_tok * seq_len) / 1e9  # Decimal GB (matching 48 GB / 19.0 GB convention)
            seq_gib = (b_per_tok * seq_len) / (1024**3)  # Binary GiB
            max_conc_dec = math.floor(avail_gb / seq_gb_dec) if avail_gb > 0 else 0
            max_conc_gib = math.floor(avail_gb / seq_gib) if avail_gb > 0 else 0
            b1_rows.append({
                "model": name,
                "weights_4bit_gb": m["w4_gb"],
                "avail_kv_gb": round(avail_gb, 2),
                "kv_bits": kv_bits,
                "kv_bytes_per_tok": b_per_tok,
                "kv_kib_per_tok": round(kib_per_tok, 1),
                "seq_3500_gb_decimal": round(seq_gb_dec, 4),
                "seq_3500_gib_binary": round(seq_gib, 4),
                "max_concurrent_dec": max_conc_dec,
                "max_concurrent_gib": max_conc_gib,
            })
            if name in ("Model L (32B)", "Model XL (70B)"):
                print(
                    f"  {name} | {kv_bits}-bit KV | {kib_per_tok:.0f} KiB/tok | "
                    f"avail={avail_gb:.1f} GB | per_seq={seq_gb_dec:.4f} GB ({seq_gib:.4f} GiB) | "
                    f"max_conc={max_conc_dec} (dec) / {max_conc_gib} (GiB)"
                )

    # =========================================================================
    # PART B2: TRAFFIC & WORST-HOUR THROUGHPUT
    # =========================================================================
    prompt_tok = 3200
    output_tok = 280
    turns_per_chat = 6
    peak_share = 0.70
    peak_hours = 4.0

    scenarios = {
        "Normal day": 1500,
        "Counselling season (Jun-Sep)": 22000,
        "Result day": 60000,
    }
    b2_rows = []
    print("\n=== PART B2: PEAK HOUR TRAFFIC (70% in 4 hrs, 6 turns/chat, 3200 in / 280 out) ===")
    for sname, chats_day in scenarios.items():
        peak_chats_hr = (chats_day * peak_share) / peak_hours
        req_hr = peak_chats_hr * turns_per_chat
        req_s = req_hr / 3600.0
        req_s_after_5pct_queue = req_s * 0.95
        prompt_tps = req_s * prompt_tok
        output_tps = req_s * output_tok
        # With 75% prefix/context cache hit on prompt (effective 800 new prompt tokens/turn)
        eff_prompt_tps_cached = req_s * 800
        b2_rows.append({
            "scenario": sname,
            "chats_per_day": chats_day,
            "peak_chats_per_hr": round(peak_chats_hr, 1),
            "req_per_sec": round(req_s, 3),
            "req_per_sec_95pct": round(req_s_after_5pct_queue, 3),
            "raw_prompt_tok_s": round(prompt_tps, 1),
            "cached_prompt_tok_s_800": round(eff_prompt_tps_cached, 1),
            "output_tok_s": round(output_tps, 1),
        })
        print(
            f"  {sname}: {req_s:.2f} req/s (95%: {req_s_after_5pct_queue:.2f}) | "
            f"prompt={prompt_tps:,.0f} tok/s | output={output_tps:,.0f} tok/s"
        )

    # =========================================================================
    # PART B3: HIRRX MATCH OVERNIGHT BACKLOG (2,40,000 RESUMES, 3,500 JOBS)
    # =========================================================================
    backlog_resumes = 240_000
    scanned_frac = 0.30
    scanned_resumes = int(backlog_resumes * scanned_frac)  # 72,000
    open_jobs = 3_500
    # CPU OCR: 2 x 32-core (64 cores) -> ~25 pages/sec across 64 cores (~2.5 pages/resume avg = 180k pages -> ~2 hrs CPU, 0 GPU hrs)
    # Stage 1: GPU Dense Embedding (bge-m3 / e5-large, 560M params): ~400 resumes/sec -> 240k / 400 = 600s = 0.17 GPU-hr
    # Stage 2: Vector ANN top-50 jobs per resume (or top-200 resumes per job = 700,000 pairs)
    # Cross-encoder re-rank (bge-reranker-large, 560M) on 700,000 pairs at ~350 pairs/sec -> 2,000s = 0.56 GPU-hr
    # Stage 3: LLM 2-line explanation ONLY for top-20 candidates per open job = 3,500 * 20 = 70,000 explanations
    # Using Model M (14B) batched at ~500 output tok/s, 80 tok/explanation -> 5.6M tok / 500 = 11,200s = 3.11 GPU-hr
    # Total GPU hours for full backlog: 0.17 + 0.56 + 3.11 = 3.84 GPU-hr (fits easily in 8-hr overnight window 11 PM - 7 AM!)
    emb_gpu_hr = (backlog_resumes / 400.0) / 3600.0
    rerank_pairs = open_jobs * 200  # top 200 candidates per open job
    rerank_gpu_hr = (rerank_pairs / 350.0) / 3600.0
    llm_explanations = open_jobs * 20  # top 20 per job explained by LLM
    llm_tokens = llm_explanations * 80  # 80 tokens per 2-line explanation
    llm_gpu_hr = (llm_tokens / 500.0) / 3600.0  # batched Model M/S ~500 out tok/s
    total_backlog_gpu_hr = emb_gpu_hr + rerank_gpu_hr + llm_gpu_hr
    print(
        f"\n=== PART B3: HIRRX BACKLOG GPU-HOURS ===\n"
        f"  Embeddings (240k resumes): {emb_gpu_hr:.2f} GPU-hr\n"
        f"  Cross-encoder (700k pairs): {rerank_gpu_hr:.2f} GPU-hr\n"
        f"  LLM explanations (top-20 x 3,500 jobs = 70k): {llm_gpu_hr:.2f} GPU-hr\n"
        f"  Total backlog GPU time: {total_backlog_gpu_hr:.2f} GPU-hr (fits in 8-hr overnight window)"
    )

    # =========================================================================
    # PART F1: 3-YEAR TCO IN INR (ON-PREM 1 GPU vs 2 GPU vs CLOUD)
    # =========================================================================
    # Annual NEET.info volume:
    # - 122 days Counselling season @ 22,000 chats/day = 2,684,000 chats
    # - 2 Result days @ 60,000 chats/day = 120,000 chats
    # - 241 Normal days @ 1,500 chats/day = 361,500 chats
    # Total chats/year = 3,165,500 chats/yr (~9.50M chats over 3 years)
    annual_chats = 122 * 22_000 + 2 * 60_000 + 241 * 1_500
    chats_3yr = annual_chats * 3
    turns_3yr = chats_3yr * turns_per_chat

    # Annual Hirrx volume:
    # Backlog once: 240,000 resumes; Weekly: 4,000 * 52 = 208,000/yr -> 3 yrs = 240,000 + 624,000 = 864,000 resumes
    resumes_3yr = 240_000 + 3 * (4_000 * 52)

    # Token volumes over 3 years:
    neet_in_tok_3yr = turns_3yr * prompt_tok
    neet_out_tok_3yr = turns_3yr * output_tok
    # Hirrx cloud equivalent if LLM scored/explained top-20 per job + weekly new resumes against top-5 matching jobs:
    # Assume 1,900 resume + 700 JD = 2,600 in + 80 out per resume-job LLM eval; say avg 3 LLM evals per resume
    hirrx_in_tok_3yr = resumes_3yr * 3 * 2600
    hirrx_out_tok_3yr = resumes_3yr * 3 * 80

    total_in_tok_3yr = neet_in_tok_3yr + hirrx_in_tok_3yr
    total_out_tok_3yr = neet_out_tok_3yr + hirrx_out_tok_3yr

    # Cloud costs (INR 42 / 1M input, INR 170 / 1M output)
    cloud_in_cost = (total_in_tok_3yr / 1e6) * 42.0
    cloud_out_cost = (total_out_tok_3yr / 1e6) * 170.0
    cloud_api_3yr = cloud_in_cost + cloud_out_cost

    # Power calculations (On-prem 1 GPU):
    # Assume 10 hrs/day active load (4 hrs evening peak + 6 hrs daytime/overnight batch) + 14 hrs/day idle
    # 1 GPU: 1.2 kW load, 0.35 kW idle -> daily kWh = 10*1.2 + 14*0.35 = 16.9 kWh/day -> 6,168.5 kWh/yr
    kwh_yr_1gpu = 365 * (10 * 1.2 + 14 * 0.35)
    power_3yr_1gpu = kwh_yr_1gpu * 3 * 9.80
    # 2 GPUs: add ~0.35 kW under load, ~0.05 kW idle -> 10*1.55 + 14*0.40 = 21.1 kWh/day
    kwh_yr_2gpu = 365 * (10 * 1.55 + 14 * 0.40)
    power_3yr_2gpu = kwh_yr_2gpu * 3 * 9.80

    # Fixed & People costs (36 months):
    workstation_capex = 14_80_000  # Sunk, but included in full TCO (we also show incremental)
    ups_ac_capex = 2_10_000
    ups_ac_opex_3yr = 6_500 * 36  # 2,34,000
    gpu2_capex = 8_90_000
    replacement_risk_1gpu = 1_50_000  # 10% hardware/PSU/SSD/fan reserve over 3 yrs
    replacement_risk_2gpu = 2_25_000

    # Engineer time: Lead AI Dev (assumed INR 1,25,000/mo = 15 LPA) for 36 mos + Junior (INR 55,000/mo) from Apr 2027 (32 mos)
    lead_ctc_mo = 1_25_000
    junior_ctc_mo = 55_000
    eng_3yr = (lead_ctc_mo * 36) + (junior_ctc_mo * 32)  # 45,00,000 + 17,60,000 = 62,60,000

    # Note: In Cloud plan, you still need engineers for RAG/eval/product (~75% of eng time or same 2-person team).
    # We report both "Infra-only TCO" and "Full TCO incl. Engineering".
    infra_1gpu_3yr = workstation_capex + ups_ac_capex + ups_ac_opex_3yr + power_3yr_1gpu + replacement_risk_1gpu
    infra_2gpu_3yr = infra_1gpu_3yr + gpu2_capex + (power_3yr_2gpu - power_3yr_1gpu) + (replacement_risk_2gpu - replacement_risk_1gpu)
    full_1gpu_3yr = infra_1gpu_3yr + eng_3yr
    full_2gpu_3yr = infra_2gpu_3yr + eng_3yr
    full_cloud_3yr = cloud_api_3yr + eng_3yr  # assuming same engineering team builds/maintains app

    # Unit costs (allocating 85% of infra/eng to NEET.info, 15% to Hirrx based on GPU-hour share, or reporting blended):
    cost_per_1k_chats_1gpu_infra = (infra_1gpu_3yr * 0.85) / (chats_3yr / 1000.0)
    cost_per_1k_chats_1gpu_full = (full_1gpu_3yr * 0.85) / (chats_3yr / 1000.0)
    cost_per_resume_1gpu_infra = (infra_1gpu_3yr * 0.15) / resumes_3yr
    cost_per_resume_1gpu_full = (full_1gpu_3yr * 0.15) / resumes_3yr

    cost_per_1k_chats_cloud_api = (cloud_api_3yr * (neet_in_tok_3yr + neet_out_tok_3yr) / (total_in_tok_3yr + total_out_tok_3yr)) / (chats_3yr / 1000.0)

    # Break-even chat volume (Infra 1-GPU vs Cloud API):
    # Cloud cost per chat (6 turns * (3200*42/1e6 + 280*170/1e6)) = 6 * (0.1344 + 0.0476) = INR 1.092 / chat
    cloud_cost_per_chat = turns_per_chat * ((prompt_tok / 1e6) * 42.0 + (output_tok / 1e6) * 170.0)
    breakeven_chats_1gpu_infra = infra_1gpu_3yr / cloud_cost_per_chat
    breakeven_chats_2gpu_infra = infra_2gpu_3yr / cloud_cost_per_chat

    print("\n=== PART F1: 3-YEAR TCO IN INR ===")
    print(f"  3-yr Chats: {chats_3yr:,} ({turns_3yr:,} turns) | 3-yr Resumes: {resumes_3yr:,}")
    print(f"  1-GPU Infra 3-yr TCO: INR {infra_1gpu_3yr:,.0f} | Full (incl. Eng): INR {full_1gpu_3yr:,.0f}")
    print(f"  2-GPU Infra 3-yr TCO: INR {infra_2gpu_3yr:,.0f} | Full (incl. Eng): INR {full_2gpu_3yr:,.0f}")
    print(f"  Cloud API-only 3-yr:  INR {cloud_api_3yr:,.0f} | Full (incl. Eng): INR {full_cloud_3yr:,.0f}")
    print(f"  Cloud cost/chat: INR {cloud_cost_per_chat:.3f} -> Break-even (1-GPU infra): {breakeven_chats_1gpu_infra:,.0f} chats; (2-GPU): {breakeven_chats_2gpu_infra:,.0f} chats")
    print(f"  1-GPU Cost/1k chats: INR {cost_per_1k_chats_1gpu_infra:.1f} (infra) / INR {cost_per_1k_chats_1gpu_full:.1f} (full)")
    print(f"  1-GPU Cost/resume:   INR {cost_per_resume_1gpu_infra:.2f} (infra) / INR {cost_per_resume_1gpu_full:.2f} (full)")

    # Write CSV appendices
    with open(out_dir / "part_b1_kv_cache.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(b1_rows[0].keys()))
        w.writeheader()
        w.writerows(b1_rows)

    with open(out_dir / "part_b2_traffic.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(b2_rows[0].keys()))
        w.writeheader()
        w.writerows(b2_rows)

    tco_rows = [
        {"line_item": "Workstation (sunk)", "onprem_1gpu_inr": workstation_capex, "onprem_2gpu_inr": workstation_capex, "cloud_hypothetical_inr": 0},
        {"line_item": "Second RTX 6000 GPU", "onprem_1gpu_inr": 0, "onprem_2gpu_inr": gpu2_capex, "cloud_hypothetical_inr": 0},
        {"line_item": "UPS & Split AC (Capex)", "onprem_1gpu_inr": ups_ac_capex, "onprem_2gpu_inr": ups_ac_capex, "cloud_hypothetical_inr": 0},
        {"line_item": "UPS & AC Upkeep (36 mos)", "onprem_1gpu_inr": ups_ac_opex_3yr, "onprem_2gpu_inr": ups_ac_opex_3yr, "cloud_hypothetical_inr": 0},
        {"line_item": "Electricity (3 yrs @ 9.80/kWh)", "onprem_1gpu_inr": round(power_3yr_1gpu), "onprem_2gpu_inr": round(power_3yr_2gpu), "cloud_hypothetical_inr": 0},
        {"line_item": "Hardware Replacement Reserve", "onprem_1gpu_inr": replacement_risk_1gpu, "onprem_2gpu_inr": replacement_risk_2gpu, "cloud_hypothetical_inr": 0},
        {"line_item": "Cloud Token API (3 yrs)", "onprem_1gpu_inr": 0, "onprem_2gpu_inr": 0, "cloud_hypothetical_inr": round(cloud_api_3yr)},
        {"line_item": "Infra-Only 3-Yr TCO", "onprem_1gpu_inr": round(infra_1gpu_3yr), "onprem_2gpu_inr": round(infra_2gpu_3yr), "cloud_hypothetical_inr": round(cloud_api_3yr)},
        {"line_item": "Engineering Team (Lead 36m + Jr 32m)", "onprem_1gpu_inr": eng_3yr, "onprem_2gpu_inr": eng_3yr, "cloud_hypothetical_inr": eng_3yr},
        {"line_item": "Full 3-Yr TCO (Infra + Eng)", "onprem_1gpu_inr": round(full_1gpu_3yr), "onprem_2gpu_inr": round(full_2gpu_3yr), "cloud_hypothetical_inr": round(full_cloud_3yr)},
    ]
    with open(out_dir / "part_f1_tco_3yr.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tco_rows[0].keys()))
        w.writeheader()
        w.writerows(tco_rows)


if __name__ == "__main__":
    main()
