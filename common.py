import os
import json
import socket
import struct
import platform
import subprocess
from typing import List, Dict, Tuple, Optional


def configure_cpu_environment(logical_cores: List[int]) -> int:
    """
    Pin process to specific Windows logical CPU IDs and restrict OpenMP/MKL
    threads BEFORE importing numpy or torch.
    On Ryzen 7 5700X3D (Windows 10), even logical IDs [0, 2, 4, 6, 8, 10, 12, 14]
    correspond to distinct physical cores (1 thread per physical core).
    """
    num_threads = len(logical_cores)
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(num_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(num_threads)
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

    try:
        import psutil
        p = psutil.Process()
        p.cpu_affinity(logical_cores)
        p.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
    except Exception as exc:
        print(f"[WARN] Could not configure CPU affinity/priority {logical_cores}: {exc}")

    return num_threads


# Deferred heavy imports until after configure_cpu_environment() can be called
MODEL_ID = "./llama-3.2-1b"
HOST = "127.0.0.1"
PORT = 5000

LOCAL_CORES = [2, 4, 6]              # 3 Physical Cores (Cores 1, 2, 3; Core 0 [0, 1] left free for OS)
EDGE_CORES = [4, 6, 8, 10, 12, 14]   # 6 Physical Cores (Cores 2, 3, 4, 5, 6, 7)
SPLIT_POINTS = list(range(17))       # All integer split points k in {0, 1, ..., 16}
BANDWIDTHS_MBPS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 10.0, 20.0, 35.0]  # Emulated throughput B in Mbps (10^6 bits/s)


def get_system_metadata(role: str, logical_cores: List[int]) -> Dict:
    import torch
    import transformers

    cpu_name = platform.processor()
    try:
        out = subprocess.check_output(
            ["wmic", "cpu", "get", "Name"], stderr=subprocess.DEVNULL
        ).decode(errors="ignore")
        lines = [ln.strip() for ln in out.splitlines() if ln.strip() and "Name" not in ln]
        if lines:
            cpu_name = lines[0]
    except Exception:
        pass

    return {
        "role": role,
        "cpu_name": cpu_name,
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "model_id": MODEL_ID,
        "dtype": "torch.bfloat16",
        "logical_cores_pinned": logical_cores,
        "num_threads": torch.get_num_threads(),
    }


# ---------------------------------------------------------------------------
# Multi-Turn Conversation Trace (Cumulative History, No Cross-Turn KV Reuse)
# ---------------------------------------------------------------------------
RAW_USER_TURNS = [
    "Hello! Can you briefly explain what split computing is in edge networks?",
    "How does Time-to-First-Token differ from token generation throughput during LLM inference?",
    "Why does the prefill phase scale differently with input sequence length compared to the decode phase?",
    "Suppose we partition a 16-layer transformer model between a 2-core local client and a 4-core edge server. What data crosses the network at split point k?",
    "Calculate the exact payload size in bytes for a batch size of 1, sequence length of 256 tokens, hidden dimension of 2048, and bfloat16 precision.",
    "Under low network bandwidth such as 5 Mbps, why might full local execution outperform an intermediate split even when the edge server is twice as fast?",
    "Now consider 50 Mbps bandwidth and a long prompt of 700 tokens. Describe the trade-off between local compute savings and activation transmission latency.",
    "In a multi-turn chat application where previous-turn KV caches are not retained, how does the input context length n evolve across turns 1 through 10?",
    "Compare using a per-layer latency regression model versus a uniform average-layer model when estimating prefill execution time across transformer blocks.",
    "Summarize the algorithmic problem of choosing the optimal split point k in {0, 1, ..., L} at each turn to minimize TTFT under time-varying bandwidth.",
]

# Designate Turns 3 and 8 (1-indexed) as held-out validation points for Task 4.D
HELD_OUT_TURNS = {3, 8}


def build_conversation_trace(tokenizer) -> List[Dict]:
    """
    Constructs cumulative multi-turn prompts matching standard chat formatting.
    Each turn includes the full accumulated conversation history.
    """
    trace = []
    history_blocks = []
    for idx, user_msg in enumerate(RAW_USER_TURNS, start=1):
        history_blocks.append(f"User: {user_msg}\nAssistant:")
        full_prompt = "\n\n".join(history_blocks)
        enc = tokenizer(full_prompt, return_tensors="pt")
        n_tokens = int(enc["input_ids"].shape[1])
        trace.append({
            "turn": idx,
            "is_held_out": idx in HELD_OUT_TURNS,
            "prompt_text": full_prompt,
            "prompt_utf8_bytes": len(full_prompt.encode("utf-8")),
            "input_tokens": n_tokens,
        })
        # Append a synthetic assistant reply of ~35 tokens so context grows realistically
        history_blocks[-1] += (
            " Split inference partitions transformer layers across local and edge nodes, "
            "trading off local compute latency against intermediate activation transfer time."
        )
    return trace


# ---------------------------------------------------------------------------
# Exact Wire Serialization for bfloat16 Tensors & Socket Framing
# ---------------------------------------------------------------------------
def send_frame(sock: socket.socket, header: Dict, payload: bytes = b"") -> int:
    """
    Sends a JSON header + raw binary payload over TCP.
    Returns exact payload byte count S used for network emulation.
    """
    header_bytes = json.dumps(header).encode("utf-8")
    prefix = struct.pack("!II", len(header_bytes), len(payload))
    sock.sendall(prefix + header_bytes + payload)
    return len(payload)


def recv_exact(sock: socket.socket, num_bytes: int) -> bytes:
    buf = bytearray(num_bytes)
    view = memoryview(buf)
    received = 0
    while received < num_bytes:
        n = sock.recv_into(view[received:], num_bytes - received)
        if n == 0:
            raise ConnectionError("Socket closed while reading frame.")
        received += n
    return bytes(buf)


def recv_frame(sock: socket.socket) -> Tuple[Dict, bytes]:
    prefix = recv_exact(sock, 8)
    header_len, payload_len = struct.unpack("!II", prefix)
    header = json.loads(recv_exact(sock, header_len).decode("utf-8"))
    payload = recv_exact(sock, payload_len) if payload_len > 0 else b""
    return header, payload


def serialize_bf16_tensor(tensor) -> Tuple[bytes, List[int]]:
    """
    Serializes a contiguous torch.bfloat16 tensor to raw bytes (2 bytes/element)
    using its underlying PyTorch storage buffer without NumPy.
    """
    import torch
    t = tensor.detach().contiguous().to(torch.bfloat16).cpu()
    raw = bytes(t.untyped_storage())
    return raw, list(t.shape)


def deserialize_bf16_tensor(raw: bytes, shape: List[int]):
    """
    Reconstructs a torch.bfloat16 tensor directly from raw wire bytes.
    """
    import torch
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape)


# ---------------------------------------------------------------------------
# Partitioned Llama-3.2 Prefill Execution Helper
# ---------------------------------------------------------------------------
def build_causal_mask_and_pos(model, hidden_states):
    """
    Builds causal attention mask and RoPE position embeddings compatible
    with Hugging Face LlamaModel internals across transformers versions.
    """
    import torch
    seq_len = hidden_states.shape[1]
    device = hidden_states.device
    dtype = hidden_states.dtype

    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    cache_position = torch.arange(seq_len, device=device)

    # Standard upper-triangular causal mask: 0 for allowed, -inf for masked
    causal_mask = torch.full(
        (seq_len, seq_len), fill_value=torch.finfo(dtype).min, device=device, dtype=dtype
    )
    causal_mask = torch.triu(causal_mask, diagonal=1).unsqueeze(0).unsqueeze(0)

    position_embeddings = None
    if hasattr(model.model, "rotary_emb"):
        position_embeddings = model.model.rotary_emb(hidden_states, position_ids)

    return causal_mask, position_ids, cache_position, position_embeddings


def run_decoder_layers(model, hidden_states, start_idx: int, end_idx: int):
    """
    Executes transformer layers [start_idx, end_idx) in prefill mode (no KV cache).
    """
    if start_idx >= end_idx:
        return hidden_states

    causal_mask, position_ids, cache_position, position_embeddings = build_causal_mask_and_pos(
        model, hidden_states
    )

    for idx in range(start_idx, end_idx):
        layer = model.model.layers[idx]
        kwargs = {
            "attention_mask": causal_mask,
            "position_ids": position_ids,
            "cache_position": cache_position,
            "use_cache": False,
        }
        if position_embeddings is not None:
            kwargs["position_embeddings"] = position_embeddings

        out = layer(hidden_states, **kwargs)
        hidden_states = out[0] if isinstance(out, tuple) else out

    return hidden_states


def verify_partition_equivalence(model, tokenizer) -> None:
    """
    Sanity-checks on startup that partitioned layer execution produces the exact
    same first token as standard model(input_ids).
    """
    import torch
    inputs = tokenizer("Verification test prompt for split execution.", return_tensors="pt")
    with torch.no_grad():
        ref_logits = model(inputs["input_ids"], use_cache=False).logits[:, -1, :]
        ref_tok = int(torch.argmax(ref_logits, dim=-1).item())

        h = model.model.embed_tokens(inputs["input_ids"])
        h = run_decoder_layers(model, h, 0, 8)
        h = run_decoder_layers(model, h, 8, len(model.model.layers))
        logits = model.lm_head(model.model.norm(h))[:, -1, :]
        split_tok = int(torch.argmax(logits, dim=-1).item())

    assert ref_tok == split_tok, f"Partition mismatch: {ref_tok} != {split_tok}"