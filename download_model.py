from huggingface_hub import snapshot_download

repo_id = "meta-llama/Llama-3.2-1B-Instruct"
local_dir = "./llama-3.2-1b"

print(f"Downloading {repo_id} to {local_dir}...")
snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    ignore_patterns=["*.pth", "original/*"] # Skips redundant Meta legacy checkpoints, downloading only Safetensors + JSONs
)
print("Download complete! Files are ready locally.")