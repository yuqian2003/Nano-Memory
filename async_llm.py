"""Minimal async client for OpenAI-compatible Chat Completions endpoints."""

import asyncio
import os

import aiohttp


async def create_completion(session, prompt, model):
    url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    payload = {
        "model": model,
        "max_tokens": 4000,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }
    for attempt in range(5):
        try:
            async with session.post(f"{url}/chat/completions", json=payload) as response:
                if response.status == 429 or response.status >= 500:
                    if attempt < 4:
                        await asyncio.sleep(2 ** attempt)
                        continue
                response.raise_for_status()
                result = await response.json()
                content = result["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("The model returned an empty response.")
                return content
        except (aiohttp.ClientConnectionError, asyncio.TimeoutError):
            if attempt == 4:
                raise
            await asyncio.sleep(2 ** attempt)


async def run_async(prompts, model="gpt-4o-mini-2024-07-18", max_concurrent=8):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY before running generation or judging.")
    semaphore = asyncio.Semaphore(max_concurrent)

    async def run_one(prompt):
        async with semaphore:
            return await create_completion(session, prompt, model)

    headers = {"Authorization": f"Bearer {api_key}"}
    async with aiohttp.ClientSession(headers=headers) as session:
        return await asyncio.gather(*(run_one(prompt) for prompt in prompts))
