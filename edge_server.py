import time
import socket
import struct
from common import (
    configure_cpu_environment,
    EDGE_CORES,
    MODEL_ID,
    HOST,
    PORT,
    get_system_metadata,
    send_frame,
    recv_frame,
    deserialize_bf16_tensor,
    run_decoder_layers,
    verify_partition_equivalence,
)

# Pin to 4 physical cores BEFORE importing torch
NUM_THREADS = configure_cpu_environment(EDGE_CORES)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def profile_edge_layers(model, tokenizer, prompts: list, repetitions: int) -> list:
    """
    Measures per-layer prefill times on the 4-core Edge instance (Task 4.B).
    """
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

    records = []
    with torch.no_grad():
        # Warmup
        warm = tokenizer("Warmup prompt.", return_tensors="pt")
        _ = model(warm["input_ids"], use_cache=False)

        for item in prompts:
            input_ids = tokenizer(item["prompt_text"], return_tensors="pt")["input_ids"]
            n_tokens = int(input_ids.shape[1])
            for rep in range(1, repetitions + 1):
                layer_times.clear()
                t0 = time.perf_counter()
                h = model.model.embed_tokens(input_ids)
                h = run_decoder_layers(model, h, 0, num_layers)
                _ = model.lm_head(model.model.norm(h))[:, -1, :]
                total_ms = (time.perf_counter() - t0) * 1000.0

                for l_idx in range(num_layers):
                    records.append({
                        "instance": "edge",
                        "cores": len(EDGE_CORES),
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
    return records


def main():
    torch.set_num_threads(NUM_THREADS)
    print(f"[EDGE] Loading {MODEL_ID} on cores {EDGE_CORES} ({NUM_THREADS} threads)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, local_files_only=True)
    model.eval()
    verify_partition_equivalence(model, tokenizer)

    num_layers = len(model.model.layers)
    meta = get_system_metadata("edge", EDGE_CORES)
    print(f"[EDGE] Model verified ({num_layers} layers). Listening on {HOST}:{PORT}...")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((HOST, PORT))
        srv.listen(1)

        conn, addr = srv.accept()
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"[EDGE] Connected to client at {addr}")

            while True:
                header, payload = recv_frame(conn)
                cmd = header.get("cmd")

                if cmd == "get_metadata":
                    send_frame(conn, {"status": "ok", "metadata": meta})

                elif cmd == "profile_layers":
                    recs = profile_edge_layers(
                        model, tokenizer, header["prompts"], header["repetitions"]
                    )
                    send_frame(conn, {"status": "ok", "records": recs})

                elif cmd == "infer_split":
                    k = int(header["k"])
                    with torch.no_grad():
                        if k == 0:
                            # Full-edge mode: receives raw prompt text bytes
                            t_other_start = time.perf_counter()
                            prompt_text = payload.decode("utf-8")
                            input_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"]
                            h = model.model.embed_tokens(input_ids)
                            t_embed_ms = (time.perf_counter() - t_other_start) * 1000.0

                            t_comp_start = time.perf_counter()
                            h = run_decoder_layers(model, h, 0, num_layers)
                            t_comp_edge_ms = (time.perf_counter() - t_comp_start) * 1000.0

                            t_head_start = time.perf_counter()
                            logits = model.lm_head(model.model.norm(h))[:, -1, :]
                            first_token_id = int(torch.argmax(logits, dim=-1).item())
                            t_head_ms = (time.perf_counter() - t_head_start) * 1000.0

                            t_other_edge_ms = t_embed_ms + t_head_ms
                        else:
                            # Intermediate split: receives bfloat16 activation tensor [1, n, 2048]
                            h = deserialize_bf16_tensor(payload, header["shape"])

                            t_comp_start = time.perf_counter()
                            h = run_decoder_layers(model, h, k, num_layers)
                            t_comp_edge_ms = (time.perf_counter() - t_comp_start) * 1000.0

                            t_head_start = time.perf_counter()
                            logits = model.lm_head(model.model.norm(h))[:, -1, :]
                            first_token_id = int(torch.argmax(logits, dim=-1).item())
                            t_other_edge_ms = (time.perf_counter() - t_head_start) * 1000.0

                    # Return first token ID as 8-byte int64 payload (S_tok = 8 bytes)
                    tok_payload = struct.pack("!q", first_token_id)
                    send_frame(
                        conn,
                        {
                            "status": "ok",
                            "first_token_id": first_token_id,
                            "t_comp_edge_ms": t_comp_edge_ms,
                            "t_other_edge_ms": t_other_edge_ms,
                        },
                        tok_payload,
                    )

                elif cmd == "shutdown":
                    send_frame(conn, {"status": "bye"})
                    print("[EDGE] Shutdown received. Exiting.")
                    break


if __name__ == "__main__":
    main()