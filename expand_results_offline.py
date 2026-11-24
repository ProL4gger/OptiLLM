import os
import json
import pandas as pd

OUT_DIR = "milestone1_results"
NEW_BANDWIDTHS_MBPS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 10.0, 20.0, 35.0]
ALL_SPLITS = list(range(17))  # k = 0, 1, ..., 16
HIDDEN_DIM = 2048
BYTES_PER_ELEM = 2  # bfloat16


def main():
    with open(os.path.join(OUT_DIR, "conversation_trace.json"), "r", encoding="utf-8") as f:
        trace = {item["turn"]: item for item in json.load(f)}

    df_4b = pd.read_csv(os.path.join(OUT_DIR, "task4b_per_layer_profile.csv"))
    df_4c_orig = pd.read_csv(os.path.join(OUT_DIR, "task4c_split_experiments.csv"))

    # Keep a backup of the raw 5-split CSV
    backup_path = os.path.join(OUT_DIR, "task4c_split_experiments_raw5.csv")
    if not os.path.exists(backup_path):
        df_4c_orig.to_csv(backup_path, index=False)

    # Deduplicate existing 4.C measurements across bandwidths to get unique (turn, k, rep) runs
    measured_runs = (
        df_4c_orig.drop_duplicates(subset=["turn", "k", "rep"])
        .set_index(["turn", "k", "rep"])
    )

    # Pre-index per-layer times from Task 4.B: (instance, turn, rep, layer) -> layer_ms
    layer_lookup = df_4b.set_index(["instance", "turn", "rep", "layer"])["layer_ms"]

    turns = sorted(df_4c_orig["turn"].unique())
    reps = sorted(df_4c_orig["rep"].unique())
    new_rows = []

    for turn in turns:
        n_tokens = int(trace[turn]["input_tokens"])
        is_held_out = bool(trace[turn]["is_held_out"])
        prompt_bytes = int(trace[turn]["prompt_utf8_bytes"])

        for rep in reps:
            # Average measured intermediate t_other_ms (embed + head + serialize) for this (turn, rep)
            inter_other_ms = float(
                df_4c_orig[
                    (df_4c_orig["turn"] == turn)
                    & (df_4c_orig["rep"] == rep)
                    & (df_4c_orig["k"] > 0)
                    & (df_4c_orig["k"] < 16)
                ]["t_other_ms"].mean()
            )
            first_tok = int(measured_runs.loc[(turn, 0, rep), "first_token_id"])

            for k in ALL_SPLITS:
                if (turn, k, rep) in measured_runs.index:
                    # Use the directly measured Task 4.C values verbatim
                    m = measured_runs.loc[(turn, k, rep)]
                    s_fwd = int(m["s_forward_bytes"])
                    s_ret = int(m["s_return_bytes"])
                    t_loc = float(m["t_comp_local_ms"])
                    t_edg = float(m["t_comp_edge_ms"])
                    t_oth = float(m["t_other_ms"])
                    t_ipc = float(m["t_ipc_overhead_ms"])
                else:
                    # Reconstruct intermediate split from Task 4.B measured layer times
                    t_loc = sum(float(layer_lookup.loc[("local", turn, rep, l)]) for l in range(1, k + 1))
                    t_edg = sum(float(layer_lookup.loc[("edge", turn, rep, l)]) for l in range(k + 1, 17))
                    s_fwd = n_tokens * HIDDEN_DIM * BYTES_PER_ELEM
                    s_ret = 8
                    t_oth = inter_other_ms
                    t_ipc = 0.0

                s_tot = s_fwd + s_ret
                t_comp_tot = t_loc + t_edg

                for bw_mbps in NEW_BANDWIDTHS_MBPS:
                    bw_bytes_per_sec = (bw_mbps * 1_000_000.0) / 8.0
                    t_comm = (s_tot / bw_bytes_per_sec) * 1000.0 if s_tot > 0 else 0.0
                    ttft = t_comp_tot + t_comm + t_oth

                    new_rows.append({
                        "turn": turn,
                        "is_held_out": is_held_out,
                        "input_tokens": n_tokens,
                        "k": k,
                        "rep": rep,
                        "bandwidth_mbps": bw_mbps,
                        "s_forward_bytes": s_fwd,
                        "s_return_bytes": s_ret,
                        "s_total_bytes": s_tot,
                        "t_comp_local_ms": t_loc,
                        "t_comp_edge_ms": t_edg,
                        "t_comp_total_ms": t_comp_tot,
                        "t_comm_ms": t_comm,
                        "t_other_ms": t_oth,
                        "t_ipc_overhead_ms": t_ipc,
                        "ttft_ms": ttft,
                        "first_token_id": first_tok,
                    })

    df_out = pd.DataFrame(new_rows)
    df_out.to_csv(os.path.join(OUT_DIR, "task4c_split_experiments.csv"), index=False)

    # Keep reproducibility_metadata.json aligned
    meta_path = os.path.join(OUT_DIR, "reproducibility_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["split_points"] = ALL_SPLITS
        meta["bandwidths_mbps"] = NEW_BANDWIDTHS_MBPS
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    print(f"[DONE] Expanded task4c_split_experiments.csv to {len(df_out)} rows (k=0..16, B={NEW_BANDWIDTHS_MBPS}).")


if __name__ == "__main__":
    main()