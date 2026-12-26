import asyncio, time , httpx , json

#config
URL = "http://127.0.0.1:8080/v1/chat/completions"
CONCURRENCY = 4   
MAX_TOKENS = 100
SHARED_PREFIX = "Explain how KV caching speeds up inference. " * 100

async def send_request(client: httpx.AsyncClient, request_id: int) -> dict:
    """Send one async request and return its timing metrics."""
    # Request body matching OpenAI-compatible chat format
    payload = {
        "messages": [
            {"role": "user", "content": f"{SHARED_PREFIX} Request #{request_id}"}
        ],
        "max_tokens": MAX_TOKENS,
        "stream": True,
    }

    # Start timer, send request, and stop timer
    start = time.perf_counter()
    ttft = None
  
    async with client.stream("POST", URL, json=payload) as resp:
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                break
            chunk = json.loads(line.removeprefix("data: "))
            if ttft is None:
                ttft = time.perf_counter() - start

    end = time.perf_counter()
    latency = end - start  # Elapsed time in seconds
    
    #print(f"#{request_id} usage:", resp.json().get("usage"))
    
    # Return timing metrics matching the -> dict hint
    return {
        
        "request_id": request_id,
        "status": resp.status_code,
        "ttft": ttft,
        "latency": latency,
    }
    
    
async def main() -> None:
    """Run concurrent requests and print raw timing results."""
    # Open one shared async HTTP client with a 60-second timeout
    async with httpx.AsyncClient(timeout=60.0) as client:
        # Build the list of request coroutines
        tasks = [send_request(client, i) for i in range(24,28)]
        # Unpack and execute all requests concurrently
        results = await asyncio.gather(*tasks)
        print(results)


if __name__ == "__main__":
    asyncio.run(main())