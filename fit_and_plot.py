import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import LOCAL_CORES, EDGE_CORES

OUT_DIR = "milestone1_results"
HIDDEN_DIM = 2048
BYTES_PER_ELEM = 2  # torch.bfloat16
NUM_LAYERS = 16


def fit_poly_per_layer(df_inst: pd.DataFrame, deg: int) -> dict:
    """
    Fits a polynomial of degree `deg` (1 = linear, 2 = quadratic) in input token
    count `n` for each layer l in 1..16 on training turns only.
    """
    train = df_inst[~df_inst["is_held_out"]]
    models = {}
    for l_idx in range(1, NUM_LAYERS + 1):
        sub = train[train["layer"] == l_idx]
        coeffs = np.polyfit(sub["input_tokens"].values, sub["layer_ms"].values, deg=deg)
        models[l_idx] = coeffs
    return models


def fit_poly_avg_layer(df_inst: pd.DataFrame, deg: int) -> np.ndarray:
    """
    Fits a single average-layer polynomial across all 16 layers on training turns.
    """
    train = df_inst[~df_inst["is_held_out"]]
    return np.polyfit(train["input_tokens"].values, train["layer_ms"].values, deg=deg)


def predict_layer_sum(n: float, k: int, local_models: dict, edge_models: dict) -> float:
    t_loc = sum(np.polyval(local_models[l], n) for l in range(1, k + 1))
    t_edg = sum(np.polyval(edge_models[l], n) for l in range(k + 1, NUM_LAYERS + 1))
    return float(t_loc + t_edg)


def predict_avg_layer_sum(n: float, k: int, local_avg: np.ndarray, edge_avg: np.ndarray) -> float:
    return float(k * np.polyval(local_avg, n) + (NUM_LAYERS - k) * np.polyval(edge_avg, n))


def error_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / np.maximum(y_true, 1e-6)) * 100.0)
    return {"MAE_ms": round(mae, 3), "RMSE_ms": round(rmse, 3), "MAPE_pct": round(mape, 2)}


def main():
    df_4a = pd.read_csv(os.path.join(OUT_DIR, "task4a_baseline_trace.csv"))
    df_4b = pd.read_csv(os.path.join(OUT_DIR, "task4b_per_layer_profile.csv"))
    df_4c = pd.read_csv(os.path.join(OUT_DIR, "task4c_split_experiments.csv"))

    # -----------------------------------------------------------------------
    # 1. Task 4.B: Per-Layer Execution Statistics & Variability
    # -----------------------------------------------------------------------
    layer_stats = (
        df_4b.groupby(["instance", "layer"])["layer_ms"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    layer_stats["cv_pct"] = (layer_stats["std"] / layer_stats["mean"]) * 100.0
    layer_stats.to_csv(os.path.join(OUT_DIR, "summary_4b_layer_stats.csv"), index=False)

    # -----------------------------------------------------------------------
    # 2. Task 4.D: Fit Candidate Latency Models & Evaluate on Held-Out Turns
    # -----------------------------------------------------------------------
    local_4b = df_4b[df_4b["instance"] == "local"]
    edge_4b = df_4b[df_4b["instance"] == "edge"]

    loc_lin_per = fit_poly_per_layer(local_4b, deg=1)
    edg_lin_per = fit_poly_per_layer(edge_4b, deg=1)
    loc_quad_per = fit_poly_per_layer(local_4b, deg=2)
    edg_quad_per = fit_poly_per_layer(edge_4b, deg=2)

    loc_lin_avg = fit_poly_avg_layer(local_4b, deg=1)
    edg_lin_avg = fit_poly_avg_layer(edge_4b, deg=1)
    loc_quad_avg = fit_poly_avg_layer(local_4b, deg=2)
    edg_quad_avg = fit_poly_avg_layer(edge_4b, deg=2)

    # Fit T_other(n, k) linearly in n for each split regime: k=0, 0<k<16, k=16
    train_4c = df_4c[~df_4c["is_held_out"]]
    other_models = {}
    for regime, cond in [
        ("full_edge", train_4c["k"] == 0),
        ("intermediate", (train_4c["k"] > 0) & (train_4c["k"] < NUM_LAYERS)),
        ("full_local", train_4c["k"] == NUM_LAYERS),
    ]:
        sub = train_4c[cond]
        other_models[regime] = np.polyfit(sub["input_tokens"].values, sub["t_other_ms"].values, deg=1)

    def predict_other(n: float, k: int) -> float:
        if k == 0:
            regime = "full_edge"
        elif k == NUM_LAYERS:
            regime = "full_local"
        else:
            regime = "intermediate"
        return float(np.polyval(other_models[regime], n))

    # Evaluate all 4 model variants on held-out observations
    held_4c = (
        df_4c[df_4c["is_held_out"]]
        .groupby(["turn", "input_tokens", "k", "bandwidth_mbps", "s_total_bytes"])
        .agg({"ttft_ms": "mean", "t_comm_ms": "mean"})
        .reset_index()
    )

    preds = {
        "Linear_PerLayer": [],
        "Linear_AvgLayer": [],
        "Quadratic_PerLayer": [],
        "Quadratic_AvgLayer": [],
    }

    for _, row in held_4c.iterrows():
        n = float(row["input_tokens"])
        k = int(row["k"])
        t_comm = float(row["t_comm_ms"])
        t_oth = predict_other(n, k)

        preds["Linear_PerLayer"].append(predict_layer_sum(n, k, loc_lin_per, edg_lin_per) + t_comm + t_oth)
        preds["Linear_AvgLayer"].append(predict_avg_layer_sum(n, k, loc_lin_avg, edg_lin_avg) + t_comm + t_oth)
        preds["Quadratic_PerLayer"].append(predict_layer_sum(n, k, loc_quad_per, edg_quad_per) + t_comm + t_oth)
        preds["Quadratic_AvgLayer"].append(predict_avg_layer_sum(n, k, loc_quad_avg, edg_quad_avg) + t_comm + t_oth)

    y_true = held_4c["ttft_ms"].values
    eval_summary = {}
    for name, y_hat in preds.items():
        held_4c[f"pred_{name}"] = y_hat
        eval_summary[name] = error_metrics(y_true, np.array(y_hat))

    held_4c.to_csv(os.path.join(OUT_DIR, "summary_4d_heldout_predictions.csv"), index=False)

    # Save fitted parameters and error comparison
    report_json = {
        "activation_bytes_formula": f"S_act = n * {HIDDEN_DIM} * {BYTES_PER_ELEM} = {HIDDEN_DIM * BYTES_PER_ELEM} * n bytes",
        "held_out_error_metrics": eval_summary,
        "linear_avg_layer_coeffs_ms": {
            "local_slope_intercept": [float(x) for x in loc_lin_avg],
            "edge_slope_intercept": [float(x) for x in edg_lin_avg],
        },
        "quadratic_avg_layer_coeffs_ms": {
            "local_a_b_c": [float(x) for x in loc_quad_avg],
            "edge_a_b_c": [float(x) for x in edg_quad_avg],
        },
        "t_other_linear_coeffs_ms": {
            reg: [float(x) for x in c] for reg, c in other_models.items()
        },
    }
    with open(os.path.join(OUT_DIR, "modeling_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report_json, f, indent=2)

    print("\n=== HELD-OUT PREDICTION ERRORS (TASK 4.D) ===")
    for model_name, metrics in eval_summary.items():
        print(f"{model_name:22s}: MAE = {metrics['MAE_ms']} ms | RMSE = {metrics['RMSE_ms']} ms | MAPE = {metrics['MAPE_pct']}%")

    # -----------------------------------------------------------------------
    # 3. Generate Milestone 1 Report Figures
    # -----------------------------------------------------------------------
    # Figure 1: Per-layer mean latency across layers 1..16 (Local vs Edge)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for inst, label in [
        ("local", f"Local ({len(LOCAL_CORES)} Cores)"),
        ("edge", f"Edge ({len(EDGE_CORES)} Cores)"),
    ]:
        sub = df_4b[df_4b["instance"] == inst].groupby("layer")["layer_ms"].agg(["mean", "std"]).reset_index()
        ax.errorbar(sub["layer"], sub["mean"], yerr=sub["std"], marker="o", capsize=3, label=label)
    ax.set_xlabel("Transformer Layer Index (1..16)")
    ax.set_ylabel("Mean Prefill Layer Time (ms)")
    ax.set_title("Per-Layer Prefill Execution Time Across All Context Lengths")
    ax.set_xticks(range(1, NUM_LAYERS + 1))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_per_layer_distribution.png"), dpi=200)
    plt.close(fig)

    # Figure 2: Single-layer latency scaling vs input token count n
    fig, ax = plt.subplots(figsize=(8, 4.5))
    n_grid = np.linspace(df_4b["input_tokens"].min(), df_4b["input_tokens"].max(), 100)
    for inst, avg_quad, avg_lin, color in [
        ("local", loc_quad_avg, loc_lin_avg, "tab:blue"),
        ("edge", edg_quad_avg, edg_lin_avg, "tab:orange"),
    ]:
        sub = df_4b[df_4b["instance"] == inst].groupby("input_tokens")["layer_ms"].mean().reset_index()
        ax.scatter(sub["input_tokens"], sub["layer_ms"], color=color, label=f"{inst.capitalize()} Measured Mean")
        ax.plot(n_grid, np.polyval(avg_quad, n_grid), color=color, linestyle="-", label=f"{inst.capitalize()} Quadratic Fit")
        ax.plot(n_grid, np.polyval(avg_lin, n_grid), color=color, linestyle="--", label=f"{inst.capitalize()} Linear Fit")
    ax.set_xlabel("Input Context Length n (tokens)")
    ax.set_ylabel("Average Single-Layer Latency (ms)")
    ax.set_title("Layer Prefill Latency Scaling with Input Token Count")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_layer_scaling.png"), dpi=200)
    plt.close(fig)

    # Figure 3: Total TTFT vs Split Point k for different Emulated Bandwidths (longest turn)
    max_turn = df_4c["turn"].max()
    sub_4c = (
        df_4c[df_4c["turn"] == max_turn]
        .groupby(["k", "bandwidth_mbps", "input_tokens"])["ttft_ms"]
        .mean()
        .reset_index()
    )
    n_max = int(sub_4c["input_tokens"].iloc[0])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for bw, grp in sub_4c.groupby("bandwidth_mbps"):
        ax.plot(grp["k"], grp["ttft_ms"], marker="s", label=f"B = {bw:g} Mbps")
    ax.set_xlabel("Split Point k (Layers 1..k Local, k+1..16 Edge)")
    ax.set_ylabel("Total TTFT (ms)")
    ax.set_title(f"TTFT vs. Split Point k at Turn {max_turn} (n = {n_max} tokens)")
    ax.set_xticks(range(0, NUM_LAYERS + 1))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_split_ttft_vs_k.png"), dpi=200)
    plt.close(fig)

    # Figure 4: Measured vs Predicted TTFT on Held-Out Observations
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(y_true, held_4c["pred_Quadratic_PerLayer"], alpha=0.8, label="Quadratic Per-Layer")
    ax.scatter(y_true, held_4c["pred_Linear_AvgLayer"], alpha=0.8, marker="^", label="Linear Avg-Layer")
    lim_max = max(y_true.max(), held_4c["pred_Quadratic_PerLayer"].max()) * 1.05
    ax.plot([0, lim_max], [0, lim_max], "k--", label="Ideal y = x")
    ax.set_xlabel("Measured TTFT (ms)")
    ax.set_ylabel("Predicted TTFT (ms)")
    ax.set_title("Held-Out Validation: Measured vs. Predicted TTFT")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_model_validation.png"), dpi=200)
    plt.close(fig)

    print(f"[DONE] Saved summary tables and 4 report plots in ./{OUT_DIR}/")


if __name__ == "__main__":
    main()