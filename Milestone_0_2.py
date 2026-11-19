import time
import platform
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.streamers import BaseStreamer

class FirstTokenTimer(BaseStreamer):
    def __init__(self, start_time: float):
        self.start_time = start_time
        self.ttft = None
        self.token_count = 0

    def put(self, value):
        # First call to put() passes the prompt tensor; subsequent calls pass 1 generated token ID each
        if self.token_count == 0 and value.numel() > 1:
            return
        if self.ttft is None:
            self.ttft = time.perf_counter() - self.start_time
        self.token_count += value.numel()

    def end(self):
        pass

# 1. Configure CPU-only execution on Ryzen 7 5700X3D
device = "cpu"
torch.set_num_threads(8)

local_model_path = "./llama-3.2-1b"
official_repo_id = "meta-llama/Llama-3.2-1B-Instruct"

print(f"Loading {official_repo_id} from local disk on {device.upper()}...")
tokenizer = AutoTokenizer.from_pretrained(local_model_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    local_model_path,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    local_files_only=True
).to(device)

# 2. Tokenize chat template directly in one step (avoids duplicate <|begin_of_text|>)
messages = [
    {"role": "user", "content": "Explain the difference between throughput and latency in computer networks in two sentences."}
]
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True
).to(device)

input_token_count = inputs["input_ids"].shape[1]

# 3. Generate with exact token-ID-level TTFT tracking
print("Running CPU inference...")
start_time = time.perf_counter()
timer = FirstTokenTimer(start_time)

with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        streamer=timer,
        max_new_tokens=128,
        do_sample=False
    )

total_time = time.perf_counter() - start_time
generated_ids = output_ids[0][input_token_count:]
output_token_count = generated_ids.shape[0]
generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

# 4. Print report for screenshot and readiness note
print("\n" + "="*55)
print("MILESTONE 0.2 - MODEL READINESS REPORT")
print("="*55)
print(f"OS / Python:     {platform.system()} {platform.release()} / Python {platform.python_version()}")
print(f"Libraries:       PyTorch {torch.__version__} | Transformers {transformers.__version__}")
print(f"Hardware:         {platform.processor()}  (CPU Only, {torch.get_num_threads()} Threads)")
print(f"Model:           {official_repo_id} ({model.dtype}, eager attn)")
print(f"Input Tokens:    {input_token_count}")
print(f"Output Tokens:   {output_token_count}")
print(f"TTFT:            {timer.ttft:.4f} seconds")
print(f"Total Gen Time:  {total_time:.4f} seconds")
print("-" * 55)
print(f"Response:\n{generated_text.strip()}")
print("="*55)