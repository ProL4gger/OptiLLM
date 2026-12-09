import os
import csv
import time
import socket
import struct
from common import (
    configure_cpu_environment,
    LOCAL_CORES,
    MODEL_ID,
    HOST,
    PORT,
    build_conversation_trace,
    send_frame,
    recv_frame,
    serialize_fp32_tensor,
    run_decoder_layers,
    verify_partition_equivalence,
)

NUM_THREADS = configure_cpu_environment(LOCAL_CORES)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from partition_selector import PartitionSelector

OUT_DIR = "milestone2_results"


def execute_live_split(sock: socket.socket, model, tokenizer, prompt_text: str, k: int, bw_mbps: float) -> float:
    """Executes one real split prefill pass at split point k and returns measured TTFT (ms)."""
    num_layers = len(model.model.layers)
    with torch.no_grad():
        if k == num_layers:
            t0 = time.perf_counter()
            input_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"]
            h = model.model.embed_tokens(input_ids)
            h = run_decoder_layers(model, h, 0, num_layers)
            logits = model.lm_head(model.model.norm(h))[:, -1, :]
            _ = int(torch.argmax(logits, dim=-1).item())
            return (time.perf_counter() - t0) * 1000.0

        elif k == 0:
            prompt_bytes = prompt_text.encode("utf-8")
            s_fwd = send_frame(sock, {"cmd": "infer_split", "k": 0}, prompt_bytes)
            resp_hdr, tok_payload = recv_frame(sock)
            s_total = s_fwd + len(tok_payload)
            t_comp_and_other = float(resp_hdr["t_comp_edge_ms"]) + float(resp_hdr["t_other_edge_ms"])
            bw_bps = (bw_mbps * 1_000_000.0) / 8.0
            t_comm = (s_total / bw_bps) * 1000.0
            return t_comp_and_other + t_comm

        else:
            t_emb0 = time.perf_counter()
            input_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"]
            h = model.model.embed_tokens(input_ids)
            h = run_decoder_layers(model, h, 0, k)
            act_bytes, shape = serialize_fp32_tensor(h)
            t_local_total = (time.perf_counter() - t_emb0) * 1000.0

            s_fwd = send_frame(sock, {"cmd": "infer_split", "k": k, "shape": shape}, act_bytes)
            resp_hdr, tok_payload = recv_frame(sock)
            s_total = s_fwd + len(tok_payload)
            t_edge_total = float(resp_hdr["t_comp_edge_ms"]) + float(resp_hdr["t_other_edge_ms"])
            bw_bps = (bw_mbps * 1_000_000.0) / 8.0
            t_comm = (s_total / bw_bps) * 1000.0
            return t_local_total + t_edge_total + t_comm


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_num_threads(NUM_THREADS)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, local_files_only=True)
    model.eval()
    verify_partition_equivalence(model, tokenizer)

    trace = build_conversation_trace(tokenizer)
    selector = PartitionSelector(model_type="Linear_PerLayer")
    dynamic_bws = [35.0, 1.5, 20.0, 1.0, 10.0, 35.0, 2.0, 25.0, 1.5, 35.0]

    rows = []
    with socket.create_connection((HOST, PORT), timeout=600) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        # Warmup
        _ = execute_live_split(sock, model, tokenizer, "Warmup live run.", 8, 20.0)

        for item, bw in zip(trace, dynamic_bws):
            n = item["input_tokens"]
            p_bytes = item["prompt_utf8_bytes"]
            prompt = item["prompt_text"]

            # 1. Unconstrained adaptive choice (k in 0..16)
            t_dec0 = time.perf_counter_ns()
            k_unc, pred_unc, _ = selector.select_optimal_split(n, bw, list(range(17)), p_bytes)
            dec_unc_us = (time.perf_counter_ns() - t_dec0) / 1000.0
            meas_unc = execute_live_split(sock, model, tokenizer, prompt, k_unc, bw)

            # 2. Privacy/local-tokenization constrained adaptive choice (k in 1..16)
            t_dec1 = time.perf_counter_ns()
            k_con, pred_con, _ = selector.select_optimal_split(n, bw, list(range(1, 17)), p_bytes)
            dec_con_us = (time.perf_counter_ns() - t_dec1) / 1000.0
            meas_con = meas_unc if k_con == k_unc else execute_live_split(sock, model, tokenizer, prompt, k_con, bw)

            # 3. Live static baselines (k=0, k=8, k=16)
            meas_k0 = meas_unc if k_unc == 0 else execute_live_split(sock, model, tokenizer, prompt, 0, bw)
            meas_k8 = execute_live_split(sock, model, tokenizer, prompt, 8, bw)
            meas_k16 = meas_con if k_con == 16 else execute_live_split(sock, model, tokenizer, prompt, 16, bw)

            rows.append({
                "turn": item["turn"],
                "input_tokens": n,
                "bandwidth_mbps": bw,
                "selected_k_unconstrained": k_unc,
                "pred_ttft_unconstrained_ms": round(pred_unc, 2),
                "meas_ttft_unconstrained_ms": round(meas_unc, 2),
                "decision_time_unc_us": round(dec_unc_us, 2),
                "selected_k_constrained": k_con,
                "pred_ttft_constrained_ms": round(pred_con, 2),
                "meas_ttft_constrained_ms": round(meas_con, 2),
                "decision_time_con_us": round(dec_con_us, 2),
                "meas_full_edge_k0_ms": round(meas_k0, 2),
                "meas_fixed_k8_ms": round(meas_k8, 2),
                "meas_full_local_k16_ms": round(meas_k16, 2),
            })
            print(
                f"Turn {item['turn']:2d} | n={n:3d} | B={bw:4.1f} Mbps | "
                f"k*={k_unc} (meas={meas_unc:6.1f} ms) | "
                f"k*_priv={k_con:2d} (meas={meas_con:6.1f} ms vs local={meas_k16:6.1f} ms)",
                flush=True,
            )

        send_frame(sock, {"cmd": "shutdown"})
        _ = recv_frame(sock)

    out_csv = os.path.join(OUT_DIR, "m2_live_validation.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[DONE] Live validation saved to {out_csv}")


if __name__ == "__main__":
    main()