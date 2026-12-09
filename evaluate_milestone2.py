import os
import csv
import json
import time
import numpy as np
from transformers import AutoTokenizer
from common import MODEL_ID, build_conversation_trace
from partition_selector import PartitionSelector

OUT_DIR = "milestone2_results"


def save_csv(path: str, rows: list):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_traces(selector: PartitionSelector, trace: list):
    """
    Compares Adaptive Partitioning against Full Local (k=16), Full Edge (k=0),
    and Fixed Intermediate Splits (k in {4, 8, 12}) across three network traces:
      1. Low-Bandwidth Link (1.0 - 2.0 Mbps)
      2. High-Speed Wi-Fi Link (20.0 - 35.0 Mbps)
      3. Dynamic Time-Varying Link (fluctuating 1.0 <-> 35.0 Mbps)
    Evaluates both:
      - Unconstrained search space: K = {0, 1, ..., 16}
      - Privacy / Local-Tokenization constrained space: K = {1, ..., 16} (raw text stays local)
    """
    scenarios = {
        "Low_BW_1_to_2Mbps": [1.0, 1.0, 1.5, 1.5, 2.0, 1.0, 1.5, 2.0, 1.5, 1.0],
        "High_BW_20_to_35Mbps": [20.0, 25.0, 35.0, 30.0, 20.0, 35.0, 35.0, 25.0, 30.0, 35.0],
        "Dynamic_Varying_Link": [35.0, 1.5, 20.0, 1.0, 10.0, 35.0, 2.0, 25.0, 1.5, 35.0],
    }

    unconstrained_rows = []
    constrained_rows = []

    for scen_name, bw_seq in scenarios.items():
        for item, bw in zip(trace, bw_seq):
            n = item["input_tokens"]
            p_bytes = item["prompt_utf8_bytes"]

            # 1. Unconstrained K = {0..16}
            k_opt, ttft_opt, all_preds = selector.select_optimal_split(
                n, bw, candidate_ks=list(range(17)), prompt_bytes=p_bytes
            )
            unconstrained_rows.append({
                "scenario": scen_name,
                "turn": item["turn"],
                "input_tokens": n,
                "bandwidth_mbps": bw,
                "adaptive_k": k_opt,
                "adaptive_ttft_ms": round(ttft_opt, 3),
                "full_edge_k0_ms": round(all_preds[0], 3),
                "fixed_k4_ms": round(all_preds[4], 3),
                "fixed_k8_ms": round(all_preds[8], 3),
                "fixed_k12_ms": round(all_preds[12], 3),
                "full_local_k16_ms": round(all_preds[16], 3),
                "speedup_vs_local": round(all_preds[16] / ttft_opt, 3),
                "speedup_vs_k8": round(all_preds[8] / ttft_opt, 3),
            })

            # 2. Local-Tokenization / Privacy-Constrained K = {1..16} (raw prompt never leaves local)
            k_priv, ttft_priv, _ = selector.select_optimal_split(
                n, bw, candidate_ks=list(range(1, 17)), prompt_bytes=p_bytes
            )
            constrained_rows.append({
                "scenario": scen_name,
                "turn": item["turn"],
                "input_tokens": n,
                "bandwidth_mbps": bw,
                "adaptive_constrained_k": k_priv,
                "adaptive_constrained_ttft_ms": round(ttft_priv, 3),
                "fixed_k1_ms": round(all_preds[1], 3),
                "fixed_k4_ms": round(all_preds[4], 3),
                "fixed_k8_ms": round(all_preds[8], 3),
                "fixed_k12_ms": round(all_preds[12], 3),
                "full_local_k16_ms": round(all_preds[16], 3),
                "speedup_vs_local": round(all_preds[16] / ttft_priv, 3),
                "speedup_vs_k1": round(all_preds[1] / ttft_priv, 3),
            })

    return unconstrained_rows, constrained_rows


def benchmark_algorithm_runtime(trials: int = 5000):
    """
    Measures worst-case decision runtime vs candidate count M across:
      - Actual Llama-3.2-1B candidate subsets M in {2, 4, 6, 8, 10, 12, 14, 17}
      - Scaled transformer depths L in {16, 32, 64, 128, 256} (M = L + 1)
    Comparing O(M) prefix-sum solver against O(M^2) naive summation.
    """
    rows = []

    # Part A: Actual Llama-3.2-1B (L = 16), varying candidate set size M
    for m_count in [2, 4, 6, 8, 10, 12, 14, 17]:
        cand_ks = [int(round(i * 16 / (m_count - 1))) for i in range(m_count)]
        # Warmup
        for _ in range(200):
            PartitionSelector.benchmark_scaling_synthetic(16, cand_ks, use_prefix_sum=True)
            PartitionSelector.benchmark_scaling_synthetic(16, cand_ks, use_prefix_sum=False)

        t0 = time.perf_counter_ns()
        for _ in range(trials):
            PartitionSelector.benchmark_scaling_synthetic(16, cand_ks, use_prefix_sum=True)
        opt_us = ((time.perf_counter_ns() - t0) / trials) / 1000.0

        t1 = time.perf_counter_ns()
        for _ in range(trials):
            PartitionSelector.benchmark_scaling_synthetic(16, cand_ks, use_prefix_sum=False)
        naive_us = ((time.perf_counter_ns() - t1) / trials) / 1000.0

        rows.append({
            "benchmark_type": "Llama32_1B_Candidate_Subsets",
            "num_layers_L": 16,
            "candidate_count_M": m_count,
            "prefix_sum_O_M_us": round(opt_us, 4),
            "naive_O_M2_us": round(naive_us, 4),
            "speedup_factor": round(naive_us / max(opt_us, 1e-9), 3),
        })

    # Part B: Asymptotic scaling across larger model depths L in {16, 32, 64, 128, 256}
    for L in [16, 32, 64, 128, 256]:
        cand_ks = list(range(L + 1))
        M = len(cand_ks)
        for _ in range(100):
            PartitionSelector.benchmark_scaling_synthetic(L, cand_ks, use_prefix_sum=True)

        t0 = time.perf_counter_ns()
        for _ in range(trials):
            PartitionSelector.benchmark_scaling_synthetic(L, cand_ks, use_prefix_sum=True)
        opt_us = ((time.perf_counter_ns() - t0) / trials) / 1000.0

        t1 = time.perf_counter_ns()
        for _ in range(trials):
            PartitionSelector.benchmark_scaling_synthetic(L, cand_ks, use_prefix_sum=False)
        naive_us = ((time.perf_counter_ns() - t1) / trials) / 1000.0

        rows.append({
            "benchmark_type": "Asymptotic_Layer_Scaling",
            "num_layers_L": L,
            "candidate_count_M": M,
            "prefix_sum_O_M_us": round(opt_us, 4),
            "naive_O_M2_us": round(naive_us, 4),
            "speedup_factor": round(naive_us / max(opt_us, 1e-9), 3),
        })

    return rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    trace = build_conversation_trace(tokenizer)
    selector = PartitionSelector(model_type="Linear_PerLayer")

    unc_rows, con_rows = evaluate_traces(selector, trace)
    save_csv(os.path.join(OUT_DIR, "m2_trace_comparison.csv"), unc_rows)
    save_csv(os.path.join(OUT_DIR, "m2_constrained_trace_comparison.csv"), con_rows)

    rt_rows = benchmark_algorithm_runtime(trials=5000)
    save_csv(os.path.join(OUT_DIR, "m2_runtime_scaling.csv"), rt_rows)

    # Summarize cumulative TTFT across the Dynamic Varying Link trace
    dyn_unc = [r for r in unc_rows if r["scenario"] == "Dynamic_Varying_Link"]
    dyn_con = [r for r in con_rows if r["scenario"] == "Dynamic_Varying_Link"]

    summary = {
        "dynamic_trace_unconstrained_total_ms": {
            "adaptive_k_star": round(sum(r["adaptive_ttft_ms"] for r in dyn_unc), 2),
            "full_edge_k0": round(sum(r["full_edge_k0_ms"] for r in dyn_unc), 2),
            "fixed_k4": round(sum(r["fixed_k4_ms"] for r in dyn_unc), 2),
            "fixed_k8": round(sum(r["fixed_k8_ms"] for r in dyn_unc), 2),
            "fixed_k12": round(sum(r["fixed_k12_ms"] for r in dyn_unc), 2),
            "full_local_k16": round(sum(r["full_local_k16_ms"] for r in dyn_unc), 2),
        },
        "dynamic_trace_constrained_k_ge_1_total_ms": {
            "adaptive_k_star": round(sum(r["adaptive_constrained_ttft_ms"] for r in dyn_con), 2),
            "fixed_k1": round(sum(r["fixed_k1_ms"] for r in dyn_con), 2),
            "fixed_k4": round(sum(r["fixed_k4_ms"] for r in dyn_con), 2),
            "fixed_k8": round(sum(r["fixed_k8_ms"] for r in dyn_con), 2),
            "full_local_k16": round(sum(r["full_local_k16_ms"] for r in dyn_con), 2),
            "selected_k_sequence": [r["adaptive_constrained_k"] for r in dyn_con],
        },
        "decision_latency_M17_us": next(
            r["prefix_sum_O_M_us"] for r in rt_rows if r["benchmark_type"] == "Llama32_1B_Candidate_Subsets" and r["candidate_count_M"] == 17
        ),
    }

    with open(os.path.join(OUT_DIR, "m2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== MILESTONE 2 TRACE & COMPLEXITY SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"[DONE] Saved Milestone 2 evaluation tables to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()