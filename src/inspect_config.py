import httpx
from pathlib import Path

CONFIG_URL = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/config.json"

response = httpx.get(CONFIG_URL, follow_redirects=True)
response.raise_for_status()
config = response.json()

q_heads = config["num_attention_heads"]
kv_heads = config["num_key_value_heads"]

if kv_heads == q_heads:
    attention_type = "MHA"
elif kv_heads == 1:
    attention_type = "MQA"
else:
    attention_type = "GQA"

print(f"Q heads: {q_heads}, KV heads: {kv_heads} -> {attention_type}")

# Read RoPE settings safely (returns None if a key is missing)
rope_theta = config.get("rope_theta")
rope_scaling = config.get("rope_scaling")
print(f"RoPE theta: {rope_theta}, scaling: {rope_scaling}")


# Read RMSNorm epsilon safely (prevents division by zero)
rms_norm_eps = config.get("rms_norm_eps")
print(f"RMSNorm eps: {rms_norm_eps}")

notes_dir = Path("notes")
notes_dir.mkdir(parents=True, exist_ok=True)

# Build the Markdown anatomy report using a multi-line f-string
report = f"""# Qwen/Qwen3-0.6B Anatomy Report

- **Attention:** {attention_type} (Q heads: {q_heads}, KV heads: {kv_heads})
- **RoPE:** `rope_theta = {rope_theta}`, `rope_scaling = {rope_scaling}`
- **Normalization:** RMSNorm (`rms_norm_eps = {rms_norm_eps}`)
"""

(notes_dir / "anatomy.md").write_text(report, encoding="utf-8")