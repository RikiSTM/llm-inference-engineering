import time
import httpx

PROMPT = "Say hi in 5 words."


def benchmark(name: str, url: str, model: str) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 200,
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft = None
    chunks = 0

    with httpx.stream("POST", url, json=payload, timeout=60.0) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks += 1

    total = time.perf_counter() - t0
    decode_time = max(total - (ttft or 0.0), 1e-6)
    print(f"{name:<10} | TTFT: {ttft:.3f}s | Total: {total:.3f}s | Decode: {chunks / decode_time:.1f} tok/s")


if __name__ == "__main__":
    benchmark("mlx_lm", "http://127.0.0.1:8080/v1/chat/completions", "models/qwen3-0.6b-4bit")
