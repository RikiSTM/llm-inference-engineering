import mlx.core as mx
from mlx_lm import load

# Load the same local model without going through the HTTP server
model, tokenizer = load("models/qwen3-0.6b-4bit")

# Stop the prompt right before the city name token

prompts = [
    'Capital of Indonesia as JSON: {"name": "',
    'Capital of Australia as JSON: {"name": "',
    'Best color for a button as JSON: {"color": "',
]
rows = []
for p in prompts:
    ids = mx.array([tokenizer.encode(p)])
    probs = mx.softmax(model(ids)[0, -1])
    top2 = mx.argsort(-probs)[:2].tolist()
    # Margin = top-1 probability minus top-2 rival probability
    margin = (probs[top2[0]] - probs[top2[1]]).item() * 100
    rows.append((margin, tokenizer.decode([top2[0]]), tokenizer.decode([top2[1]]), p))

# Smallest margin (highest uncertainty) prints first
for margin, t1, t2, p in sorted(rows):
    print(f"margin={margin:5.1f}% | {t1!r} vs {t2!r} | {p}")
