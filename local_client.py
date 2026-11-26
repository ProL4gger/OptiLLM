import os
import csv
import json
from pyexpat import model
import time
import socket
import struct
from common import (
    configure_cpu_environment,
    LOCAL_CORES,
    EDGE_CORES,
    MODEL_ID,
    HOST,
    PORT,
    SPLIT_POINTS,
    BANDWIDTHS_MBPS,
    get_system_metadata,
    build_conversation_trace,
    send_frame,
    recv_frame,
    serialize_fp32_tensor,
    run_decoder_layers,
    verify_partition_equivalence,
)

# Pin to 2 physical cores BEFORE importing torch
NUM_THREADS = configure_cpu_environment(LOCAL_CORES)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

OUT_DIR = "milestone1_results"
REPETITIONS = 3
MAX_NEW_TOKENS_BASELINE = 24


def save_csv(path: str, rows: list):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_task_4a_baseline(model, tokenizer, trace: list) -> list:
    """
    Task 4.A: Baseline LLM Characterization on Local CPU.
    Logs full input context token count, generated response token count, and TTFT.
    """
    print("\n[TASK 4.A] Running baseline LLM characterization...", flush=True)
    rows = []
    with torch.no_grad():
        # Warmup
        w = tokenizer("Warmup baseline.", return_tensors="pt")
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        _ = model.generate(**w, max_new_tokens=4, do_sample=False, pad_token_id=tokenizer.eos_token_id)

        for item in trace:
            inputs = tokenizer(item["prompt_text"], return_tensors="pt")
            n_in = int(inputs["input_ids"].shape[1])

            # Run deterministic multi-token generation once per turn to log generated_tokens
            t_gen0 = time.perf_counter()
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS_BASELINE,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            total_gen_ms = (time.perf_counter() - t_gen0) * 1000.0
            n_out = int(gen_ids.shape[1] - n_in)

            for rep in range(1, REPETITIONS + 1):
                # Measure exact TTFT (prefill + first token selection)
                t0 = time.perf_counter()
                out_prefill = model(inputs["input_ids"], use_cache=False)
                first_tok = int(torch.argmax(out_prefill.logits[:, -1, :], dim=-1).item())
                ttft_ms = (time.perf_counter() - t0) * 1000.0

                rows.append({
                    "turn": item["turn"],
                    "is_held_out": item["is_held_out"],
                    "input_tokens": n_in,
                    "generated_tokens": n_out,
                    "rep": rep,
                    "ttft_ms": ttft_ms,
                    "total_generation_ms": total_gen_ms,
                    "first_token_id": first_tok,
                    "decode_tokens_per_sec": round(n_out / (total_gen_ms / 1000.0), 3) if total_gen_ms > 0 else 0.0,
                })
            print(f"  [4.A] Turn {item['turn']}/{len(trace)} (n={n_in}) complete", flush=True)
    return rows


def run_task_4b_local_layers(model, tokenizer, trace: list) -> list:
    """
    Task 4.B: Per-layer prefill execution timing on the 2-core Local instance.
    """
    print(f"[TASK 4.B] Profiling per-layer prefill execution on Local ({len(LOCAL_CORES)} cores)...")
    num_layers = len(model.model.layers)
    layer_times = {}
    start_ts = {}

    handles = []
    for idx, layer in enumerate(model.model.layers):
        def make_pre(i):
            def hook(mod, inp):
                start_ts[i] = time.perf_counter()
            return hook

        def make_post(i):
            def hook(mod, inp, out):
                layer_times[i] = (time.perf_counter() - start_ts[i]) * 1000.0
            return hook

        handles.append(layer.register_forward_pre_hook(make_pre(idx)))
        handles.append(layer.register_forward_hook(make_post(idx)))

    rows = []
    with torch.no_grad():
        for item in trace:
            input_ids = tokenizer(item["prompt_text"], return_tensors="pt")["input_ids"]
            n_tokens = int(input_ids.shape[1])

            for rep in range(1, REPETITIONS + 1):
                layer_times.clear()
                t0 = time.perf_counter()
                h = model.model.embed_tokens(input_ids)
                h = run_decoder_layers(model, h, 0, num_layers)
                _ = model.lm_head(model.model.norm(h))[:, -1, :]
                total_ms = (time.perf_counter() - t0) * 1000.0

                for l_idx in range(num_layers):
                    rows.append({
                        "instance": "local",
                        "cores": len(LOCAL_CORES),
                        "turn": item["turn"],
                        "is_held_out": item["is_held_out"],
                        "input_tokens": n_tokens,
                        "rep": rep,
                        "layer": l_idx + 1,
                        "layer_ms": layer_times[l_idx],
                        "total_prefill_ms": total_ms,
                    })

    for h in handles:
        h.remove()
    return rows


def run_task_4c_partitions(sock: socket.socket, model, tokenizer, trace: list) -> list:
    """
    Task 4.C: Static layer partitioning across k in {0, 4, 8, 12, 16}.
    Transfers real bfloat16 tensors between processes, isolates IPC overhead to avoid
    double counting, and computes T_comm = S / B across emulated bandwidths.
    """
    print("[TASK 4.C] Running partitioned execution across k in", SPLIT_POINTS)
    num_layers = len(model.model.layers)
    rows = []

    with torch.no_grad():
        for item in trace:
            prompt_text = item["prompt_text"]
            n_tokens = item["input_tokens"]

            for k in SPLIT_POINTS:
                for rep in range(1, REPETITIONS + 1):
                    if k == num_layers:
                        # Fully Local (k = 16): no network transfer (S = 0)
                        t_other0 = time.perf_counter()
                        input_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"]
                        h = model.model.embed_tokens(input_ids)
                        t_embed_ms = (time.perf_counter() - t_other0) * 1000.0

                        t_comp0 = time.perf_counter()
                        h = run_decoder_layers(model, h, 0, num_layers)
                        t_comp_local_ms = (time.perf_counter() - t_comp0) * 1000.0

                        t_head0 = time.perf_counter()
                        logits = model.lm_head(model.model.norm(h))[:, -1, :]
                        first_tok = int(torch.argmax(logits, dim=-1).item())
                        t_head_ms = (time.perf_counter() - t_head0) * 1000.0

                        t_comp_edge_ms = 0.0
                        t_other_ms = t_embed_ms + t_head_ms
                        t_ipc_ms = 0.0
                        s_forward_bytes = 0
                        s_return_bytes = 0

                    elif k == 0:
                        # Fully Edge (k = 0): sends prompt bytes, receives 8-byte first token ID
                        prompt_bytes = prompt_text.encode("utf-8")
                        t_rpc0 = time.perf_counter()
                        s_forward_bytes = send_frame(sock, {"cmd": "infer_split", "k": 0}, prompt_bytes)
                        resp_hdr, tok_payload = recv_frame(sock)
                        t_rpc_ms = (time.perf_counter() - t_rpc0) * 1000.0

                        s_return_bytes = len(tok_payload)  # 8 bytes (int64 token ID)
                        first_tok = struct.unpack("!q", tok_payload)[0]
                        t_comp_local_ms = 0.0
                        t_comp_edge_ms = float(resp_hdr["t_comp_edge_ms"])
                        t_other_ms = float(resp_hdr["t_other_edge_ms"])
                        # Isolate local loopback IPC overhead so it is not double-counted
                        t_ipc_ms = max(0.0, t_rpc_ms - (t_comp_edge_ms + t_other_ms))

                    else:
                        # Intermediate split (0 < k < 16):
                        # Local runs embed + layers 1..k, sends bfloat16 activation [1, n, 2048]
                        t_emb0 = time.perf_counter()
                        input_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"]
                        h = model.model.embed_tokens(input_ids)
                        t_embed_ms = (time.perf_counter() - t_emb0) * 1000.0

                        t_comp0 = time.perf_counter()
                        h = run_decoder_layers(model, h, 0, k)
                        t_comp_local_ms = (time.perf_counter() - t_comp0) * 1000.0

                        t_ser0 = time.perf_counter()
                        act_bytes, shape = serialize_fp32_tensor(h)
                        t_ser_ms = (time.perf_counter() - t_ser0) * 1000.0

                        t_rpc0 = time.perf_counter()
                        s_forward_bytes = send_frame(
                            sock, {"cmd": "infer_split", "k": k, "shape": shape}, act_bytes
                        )
                        resp_hdr, tok_payload = recv_frame(sock)
                        t_rpc_ms = (time.perf_counter() - t_rpc0) * 1000.0

                        s_return_bytes = len(tok_payload)  # 8 bytes
                        first_tok = struct.unpack("!q", tok_payload)[0]
                        t_comp_edge_ms = float(resp_hdr["t_comp_edge_ms"])
                        t_other_edge_ms = float(resp_hdr["t_other_edge_ms"])
                        t_other_ms = t_embed_ms + t_other_edge_ms + t_ser_ms
                        t_ipc_ms = max(0.0, t_rpc_ms - (t_comp_edge_ms + t_other_edge_ms))

                    total_s_bytes = s_forward_bytes + s_return_bytes
                    total_comp_ms = t_comp_local_ms + t_comp_edge_ms

                    # Evaluate T_comm = S / B and total TTFT for each emulated bandwidth B
                    for bw_mbps in BANDWIDTHS_MBPS:
                        bw_bytes_per_sec = (bw_mbps * 1_000_000.0) / 8.0
                        t_comm_ms = (total_s_bytes / bw_bytes_per_sec) * 1000.0 if total_s_bytes > 0 else 0.0
                        ttft_ms = total_comp_ms + t_comm_ms + t_other_ms

                        rows.append({
                            "turn": item["turn"],
                            "is_held_out": item["is_held_out"],
                            "input_tokens": n_tokens,
                            "k": k,
                            "rep": rep,
                            "bandwidth_mbps": bw_mbps,
                            "s_forward_bytes": s_forward_bytes,
                            "s_return_bytes": s_return_bytes,
                            "s_total_bytes": total_s_bytes,
                            "t_comp_local_ms": t_comp_local_ms,
                            "t_comp_edge_ms": t_comp_edge_ms,
                            "t_comp_total_ms": total_comp_ms,
                            "t_comm_ms": t_comm_ms,
                            "t_other_ms": t_other_ms,
                            "t_ipc_overhead_ms": t_ipc_ms,
                            "ttft_ms": ttft_ms,
                            "first_token_id": first_tok,
                        })
            print(f"  [4.C] Turn {item['turn']}/{len(trace)} (n={n_tokens}) complete across k=0..16", flush=True)
    return rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_num_threads(NUM_THREADS)

    print(f"[LOCAL] Loading {MODEL_ID} on cores {LOCAL_CORES} ({NUM_THREADS} threads)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, local_files_only=True)
    model.eval()
    verify_partition_equivalence(model, tokenizer)

    local_meta = get_system_metadata("local", LOCAL_CORES)
    trace = build_conversation_trace(tokenizer)

    # Save raw conversation trace
    with open(os.path.join(OUT_DIR, "conversation_trace.json"), "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2)

    # Task 4.A
    rows_4a = run_task_4a_baseline(model, tokenizer, trace)
    save_csv(os.path.join(OUT_DIR, "task4a_baseline_trace.csv"), rows_4a)

    # Task 4.B (Local side)
    rows_4b_local = run_task_4b_local_layers(model, tokenizer, trace)

    # Connect to Edge Server for Task 4.B (Edge side) and Task 4.C
    print(f"[LOCAL] Connecting to Edge server at {HOST}:{PORT}...")
    with socket.create_connection((HOST, PORT), timeout=600) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        send_frame(sock, {"cmd": "get_metadata"})
        edge_meta = recv_frame(sock)[0]["metadata"]

        with open(os.path.join(OUT_DIR, "reproducibility_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "local_node": local_meta,
                    "edge_node": edge_meta,
                    "split_points": SPLIT_POINTS,
                    "bandwidths_mbps": BANDWIDTHS_MBPS,
                    "repetitions": REPETITIONS,
                    "held_out_turns": sorted(list({t["turn"] for t in trace if t["is_held_out"]})),
                },
                f,
                indent=2,
            )

        print(f"[TASK 4.B] Requesting per-layer prefill profile from Edge ({len(EDGE_CORES)} cores)...")
        send_frame(
            sock,
            {
                "cmd": "profile_layers",
                "prompts": [
                    {
                        "turn": t["turn"],
                        "is_held_out": t["is_held_out"],
                        "prompt_text": t["prompt_text"],
                    }
                    for t in trace
                ],
                "repetitions": REPETITIONS,
            },
        )
        rows_4b_edge = recv_frame(sock)[0]["records"]
        save_csv(os.path.join(OUT_DIR, "task4b_per_layer_profile.csv"), rows_4b_local + rows_4b_edge)

        # Task 4.C
        rows_4c = run_task_4c_partitions(sock, model, tokenizer, trace)
        save_csv(os.path.join(OUT_DIR, "task4c_split_experiments.csv"), rows_4c)

        send_frame(sock, {"cmd": "shutdown"})
        _ = recv_frame(sock)

    print(f"\n[DONE] All Milestone 1 raw datasets saved to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()