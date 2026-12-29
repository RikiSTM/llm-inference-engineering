# llm_client.py
from dataclasses import dataclass
import asyncio
import random

from pydantic import BaseModel
import httpx

@dataclass
class LLMResponse:
    output: BaseModel
    thinking: str = ""
    logprobs: list[dict] | None = None


def parse_response(data: dict, schema: type[BaseModel]) -> LLMResponse:
    choice = data["choices"][0]
    message = choice["message"]

    # Separate reasoning tokens from final JSON content
    thinking = message.get("reasoning_content", "")
    content = message.get("content") or ""

    if not thinking and "</think>" in content:
        thinking, content = content.split("</think>", 1)
        thinking = thinking.replace("<think>", "").strip()
        
    content = content.strip()
        
    if content.startswith("```"):
            # Drop the first line (```json) and the closing ```
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        

    # Validate clean JSON against the caller's Pydantic schema
    output = schema.model_validate_json(content)
    logprobs = choice.get("logprobs")

    return LLMResponse(output=output, thinking=thinking, logprobs=logprobs)



async def call_llm(
    url: str,
    prompt: str,
    schema: type[BaseModel],
    semaphore: asyncio.Semaphore,
    model: str = "models/qwen3-0.6b-4bit",
    max_retries: int = 3,
    timeout: float = 60.0,
) -> LLMResponse:
    
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 256,
        # Enforce structured JSON output matching the Pydantic schema
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "schema": schema.model_json_schema(),
            },
        },
        "logprobs": True,
        "top_logprobs": 5,
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(max_retries + 1):
            # Retry on timeout while ensuring the semaphore slot is released before sleep
            try:
                async with semaphore:
                    response = await client.post(url, json=payload)
            except httpx.TimeoutException:
                if attempt == max_retries:
                    raise
                # Exponential backoff plus random jitter to avoid simultaneous retries
                delay = (2 ** attempt) + random.uniform(0, 1)
                await asyncio.sleep(delay)
                continue

            # Retry only on rate limit or server errors
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == max_retries:
                    response.raise_for_status()
                delay = (2 ** attempt) + random.uniform(0, 1)
                await asyncio.sleep(delay)
                continue

            # Stop immediately on non-retryable 4xx errors
            response.raise_for_status()
            data = response.json()
            print("RAW RESPONSE:", data)
            return parse_response(response.json(), schema)
        


if __name__ == "__main__":
    # Temporary schema for testing inside this file only
    class CityInfo(BaseModel):
        name: str
        rank: int

    async def main() -> None:
        sem = asyncio.Semaphore(2)
        res = await call_llm(
            url="http://localhost:8080/v1/chat/completions",
            prompt="Return the capital of Indonesia as JSON with name and rank 1.",
            schema=CityInfo,
            semaphore=sem,
        )
        print(res.output)

    asyncio.run(main())