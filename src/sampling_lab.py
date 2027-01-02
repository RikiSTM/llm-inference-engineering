import json
import math
import urllib.request

# 1. Server endpoint and fixed prompt
URL = "http://127.0.0.1:8080/v1/chat/completions"
PROMPT = "What is Machine?"

# 2. Request payload (1 generated token + top 5 candidate tokens)
payload = {
    "messages": [{"role": "user", "content": PROMPT}],
    "max_tokens": 10,
    "temperature": 0.0,
    "top_p": 1.0,
    "min_p" :0.10,
    "logprobs": True,
    "top_logprobs": 5,
    "chat_template_kwargs": {"enable_thinking": False},
}

# 3. Send POST request to the local inference server
# req = urllib.request.Request(
#     URL,
#     data=json.dumps(payload).encode("utf-8"),
#     headers={"Content-Type": "application/json"},
# )

# with urllib.request.urlopen(req) as resp:
#     data = json.loads(resp.read())

# # 4. Extract top 5 candidate tokens for the first output token
# steps = data["choices"][0]["logprobs"]["content"]

# # 5. Convert logprob to percentage and print each candidate
# for i, step in enumerate(steps, start=1):
#     print(f"\n--- Step {i}: picked {step['token']!r} ---")
#     for c in step["top_logprobs"]:
#         prob_pct = math.exp(c["logprob"]) * 100
#         print(f"  {c['token']!r:12} | {prob_pct:5.1f}% | logprob = {c['logprob']:.4f}")


'''Compare mixed temperatur and min_p parameter'''
# for temp in [0.0, 0.7, 1.2]:
#     payload["temperature"] = temp
    
#     for min_p in [0.0, 0.1, 0.3, 0.95]:
#             payload["min_p"] = min_p
#             req = urllib.request.Request(
#             URL,
#             data=json.dumps(payload).encode("utf-8"),
#             headers={"Content-Type": "application/json"},
#         )
#             with urllib.request.urlopen(req) as resp:
#                     data = json.loads(resp.read())  # Keep full JSON so both fields stay accessible

#             text = data["choices"][0]["message"]["content"]  # Actual sampled output text
#             steps = data["choices"][0]["logprobs"]["content"]

#             print(f"\n=== temp={temp} | actual={text!r} ===")
#             for i, step in enumerate(steps, start=1):
#                     top1 = step["top_logprobs"][0]
#                     pct = math.exp(top1["logprob"]) * 100
#                     print(f"  step {i}: picked={step['token']!r:10} | top1={top1['token']!r:10} ({pct:5.1f}%)")
                    
#                     #if i == 3:
#                     for c in step["top_logprobs"]:
#                             print(f"    cand: {c['token']!r:10} ({math.exp(c['logprob']) * 100:5.1f}%)")



'''Compare Min_p and Top_p'''
payload["temperature"] = 0.3
configs = [
    ("baseline",  1.0, 0.0),  # Both filters off
    ("top_p=0.9", 0.9, 0.0),  # Isolate top_p (min_p off)
    ("min_p=0.1", 1.0, 0.1),  # Isolate min_p (top_p off)
    ("top_p=0.5", 0.5, 0.0),  # Stricter top_p
    ("min_p=0.3", 1.0, 0.3),  # Stricter min_p
]

for label, top_p, min_p in configs:
    payload["top_p"] = top_p
    payload["min_p"] = min_p

    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read())

    text = data["choices"][0]["message"]["content"]
    print(f"{label:10} | top_p={top_p:<3} min_p={min_p:<3} | actual={text!r}")
