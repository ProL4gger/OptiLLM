import os
import pandas as pd
import matplotlib.pyplot as plt

M1_DIR = "milestone1_results"
M2_DIR = "milestone2_results"


def main():
    os.makedirs(M2_DIR, exist_ok=True)

    # 1. Plot 1: Measured vs. Predicted TTFT (Full Range + Zoomed Live Region)
    df_held = pd.read_csv(os.path.join(M1_DIR, "summary_4d_heldout_predictions.csv"))
    df_live = pd.read_csv(os.path.join(M2_DIR, "m2_live_validation.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Left panel: Full validation range (0 - 31,000 ms)
    ax = axes[0]
    ax.scatter(
        df_held["ttft_ms"],
        df_held["pred_Linear_PerLayer"],
        alpha=0.7,
        label="M1 Held-Out Turns (Turns 3 & 8)",
    )
    ax.scatter(
        df_live["meas_ttft_constrained_ms"],
        df_live["pred_ttft_constrained_ms"],
        marker="D",
        s=40,
        color="tab:red",
        label="M2 Live Trace (k* Constrained)",
    )
    lim_max = max(df_held["ttft_ms"].max(), df_live["meas_ttft_constrained_ms"].max()) * 1.05
    ax.plot([0, lim_max], [0, lim_max], "k--", label="Ideal y = x")
    ax.set_xlabel("Measured TTFT (ms)")
    ax.set_ylabel("Predicted TTFT (ms)")
    ax.set_title("Full Validation Range (0–30 s)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)

    # Right panel: Zoomed operational region (0 - 6,000 ms)
    ax = axes[1]
    held_zoom = df_held[df_held["ttft_ms"] <= 6000]
    ax.scatter(
        held_zoom["ttft_ms"],
        held_zoom["pred_Linear_PerLayer"],
        alpha=0.7,
        label="M1 Held-Out (<= 6 s)",
    )
    ax.scatter(
        df_live["meas_ttft_constrained_ms"],
        df_live["pred_ttft_constrained_ms"],
        marker="D",
        s=45,
        color="tab:red",
        label="M2 Live Constrained (k* in 1..16)",
    )
    ax.scatter(
        df_live["meas_ttft_unconstrained_ms"],
        df_live["pred_ttft_unconstrained_ms"],
        marker="s",
        s=35,
        color="tab:green",
        label="M2 Live Unconstrained (k* = 0)",
    )
    ax.plot([0, 6000], [0, 6000], "k--", label="Ideal y = x")
    ax.set_xlim(0, 6000)
    ax.set_ylim(0, 6000)
    ax.set_xlabel("Measured TTFT (ms)")
    ax.set_ylabel("Predicted TTFT (ms)")
    ax.set_title("Zoomed Operational Region (0–6 s)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(M2_DIR, "m2_fig1_measured_vs_predicted.png"), dpi=220)
    plt.close(fig)

    # 2. Plot 2: TTFT vs. Context Length n Across Baselines & Adaptive Policy
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left panel: Unconstrained K = {0..16} on Dynamic Varying Link
    ax = axes[0]
    ax.plot(df_live["input_tokens"], df_live["meas_full_local_k16_ms"], marker="o", label="Full Local (k=16)")
    ax.plot(df_live["input_tokens"], df_live["meas_fixed_k8_ms"], marker="^", label="Fixed Split (k=8)")
    ax.plot(df_live["input_tokens"], df_live["meas_full_edge_k0_ms"], marker="s", label="Full Edge (k=0)")
    ax.plot(
        df_live["input_tokens"],
        df_live["meas_ttft_unconstrained_ms"],
        linestyle="--",
        linewidth=2.2,
        color="black",
        label="Adaptive Selector (k* in 0..16)",
    )
    ax.set_xlabel("Input Context Length n (tokens)")
    ax.set_ylabel("Measured TTFT (ms)")
    ax.set_title("Unconstrained Partitioning (Dynamic Link)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)

    # Right panel: Privacy / Local-Tokenization Constrained K = {1..16}
    ax = axes[1]
    ax.plot(df_live["input_tokens"], df_live["meas_full_local_k16_ms"], marker="o", label="Full Local (k=16)")
    ax.plot(df_live["input_tokens"], df_live["meas_fixed_k8_ms"], marker="^", label="Fixed Split (k=8)")
    ax.plot(
        df_live["input_tokens"],
        df_live["meas_ttft_constrained_ms"],
        marker="D",
        linewidth=2.2,
        color="tab:red",
        label="Adaptive Selector (k* in 1..16)",
    )
    for _, r in df_live.iterrows():
        ax.annotate(
            f"k={int(r['selected_k_constrained'])}",
            (r["input_tokens"], r["meas_ttft_constrained_ms"]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7,
        )
    ax.set_xlabel("Input Context Length n (tokens)")
    ax.set_ylabel("Measured TTFT (ms)")
    ax.set_title("Constrained Partitioning (Raw Prompt Local, k >= 1)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(M2_DIR, "m2_fig2_ttft_vs_context_length.png"), dpi=220)
    plt.close(fig)

    # 3. Plot 3: TTFT vs. Split Point k with Optimal k* Highlighted
    df_4c = pd.read_csv(os.path.join(M1_DIR, "task4c_split_experiments.csv"))
    max_turn = df_4c["turn"].max()
    sub_4c = df_4c[df_4c["turn"] == max_turn].groupby(["k", "bandwidth_mbps"])["ttft_ms"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for bw in [1.0, 2.0, 5.0, 10.0, 20.0, 35.0]:
        grp = sub_4c[sub_4c["bandwidth_mbps"] == bw].sort_values("k")
        ax.plot(grp["k"], grp["ttft_ms"], marker="o", markersize=4, label=f"B = {bw:g} Mbps")
        # Highlight optimal k* for k >= 1 and global k*
        best_row = grp.loc[grp["ttft_ms"].idxmin()]
        ax.scatter([best_row["k"]], [best_row["ttft_ms"]], color="black", zorder=5, s=45)

    ax.set_xlabel("Split Point k (Layers 1..k Local, k+1..16 Edge)")
    ax.set_ylabel("Total TTFT (ms)")
    ax.set_title(f"TTFT vs. Split Point k at Turn {max_turn} (Optimal k* Marked)")
    ax.set_xticks(range(17))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(M2_DIR, "m2_fig3_ttft_vs_split_point.png"), dpi=220)
    plt.close(fig)

    # 4. Plot 4: Algorithm Runtime vs. Candidate Count M
    df_rt = pd.read_csv(os.path.join(M2_DIR, "m2_runtime_scaling.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    sub_m17 = df_rt[df_rt["benchmark_type"] == "Llama32_1B_Candidate_Subsets"]
    ax = axes[0]
    ax.plot(sub_m17["candidate_count_M"], sub_m17["prefix_sum_O_M_us"], marker="o", label="Prefix-Sum Solver O(L + M)")
    ax.plot(sub_m17["candidate_count_M"], sub_m17["naive_O_M2_us"], marker="s", linestyle="--", label="Naive Summation O(L · M)")
    ax.set_xlabel("Candidate Split Count M (L = 16)")
    ax.set_ylabel("Mean Decision Time (microseconds)")
    ax.set_title("Decision Latency vs. Candidate Count (Llama-3.2-1B)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    sub_asym = df_rt[df_rt["benchmark_type"] == "Asymptotic_Layer_Scaling"]
    ax = axes[1]
    ax.plot(sub_asym["candidate_count_M"], sub_asym["prefix_sum_O_M_us"], marker="o", label="Prefix-Sum Solver O(M)")
    ax.plot(sub_asym["candidate_count_M"], sub_asym["naive_O_M2_us"], marker="s", linestyle="--", label="Naive Summation O(M^2)")
    ax.set_xlabel("Candidate Split Count M = L + 1")
    ax.set_ylabel("Mean Decision Time (microseconds)")
    ax.set_title("Asymptotic Complexity Scaling (L = 16..256)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(M2_DIR, "m2_fig4_runtime_vs_candidates.png"), dpi=220)
    plt.close(fig)

    print(f"[DONE] Saved all 4 Milestone 2 plots in ./{M2_DIR}/")


if __name__ == "__main__":
    main()