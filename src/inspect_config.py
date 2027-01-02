import httpx
from pathlib import Path

CONFIG_URL = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/config.json"

response = httpx.get(CONFIG_URL, follow_redirects=True)
response.raise_for_status()
config = response.json()

q_heads = config["num_attention_heads"]
kv_heads = config["num_key_value_heads"]

if kv_heads == q_heads:
    # Multi-Head Attention (MHA). Basically the classic setup where every single
    # query head gets its own dedicated key and value head (1:1). It gives the
    # model the most freedom to look at different things at once, though the
    # catch is that the KV cache grows pretty fast on longer contexts.
    attention_type = "MHA"
elif kv_heads == 1:
    # Multi-Query Attention (MQA). Here, all query heads have to share just one
    # key head and one value head. That shrinks the KV cache a lot and makes
    # decoding much easier on memory bandwidth, even though squeezing everything
    # through a single KV pair can hurt quality a bit.
    attention_type = "MQA"
else:
    # Grouped-Query Attention (GQA). Instead of going all the way down to one
    # KV head or giving every query head its own, we split the query heads into
    # groups and let each group share one KV head. It is a nice middle ground
    # that saves plenty of memory compared to MHA without giving up much quality.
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