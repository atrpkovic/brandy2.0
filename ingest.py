# ingest.py
# Ingest prompts via Hyperbolic Chat Completions API and save NDJSON.
# Provider: Hyperbolic only (meta-llama/Meta-Llama-3-70B-Instruct)

import argparse
import asyncio
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
from dotenv import load_dotenv

HYPERBOLIC_BASE = "https://api.hyperbolic.xyz/v1/chat/completions"
HYPERBOLIC_MODEL = "meta-llama/Meta-Llama-3-70B-Instruct"
HYPERBOLIC_API_KEY_ENV = "HYPERBOLIC_API_KEY"

# ----------------- Helpers -----------------

def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def read_prompts(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def ensure_outdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def build_payload(
    model: str,
    system_prompt: Optional[str],
    user_prompt: str,
    temperature: float,
    top_p: float,
    max_tokens: Optional[int],
) -> Dict[str, Any]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    if max_tokens is not None and max_tokens > 0:
        payload["max_tokens"] = max_tokens
    return payload

def extract_answer(data: Dict[str, Any]) -> str:
    try:
        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        return content.strip()
    except Exception:
        return ""

async def post_with_retries(
    session: aiohttp.ClientSession,
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout_s: int,
    max_retries: int = 5,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    for attempt in range(1, max_retries + 1):
        try:
            async with session.post(url, headers=headers, json=payload, timeout=timeout_s) as resp:
                status = resp.status
                text = await resp.text()
                if status == 200:
                    try:
                        return json.loads(text), None
                    except Exception as e:
                        return None, f"JSON decode error: {e}"
                elif status in (429, 500, 502, 503, 504):
                    delay = min(20, (2 ** attempt) + random.uniform(0, 1))
                    await asyncio.sleep(delay)
                    continue
                else:
                    return None, f"HTTP {status}: {text[:1000]}"
        except asyncio.TimeoutError:
            delay = min(20, (2 ** attempt) + random.uniform(0, 1))
            await asyncio.sleep(delay)
            continue
        except aiohttp.ClientError as e:
            return None, f"ClientError: {e}"
    return None, "Max retries exceeded"

# ----------------- Main ingest logic -----------------

async def worker(
    name: str,
    queue: "asyncio.Queue[Tuple[int, str]]",
    session: aiohttp.ClientSession,
    url: str,
    headers: Dict[str, str],
    model: str,
    system_prompt: Optional[str],
    temperature: float,
    top_p: float,
    max_tokens: Optional[int],
    out_f,
    lock: asyncio.Lock,
    timeout_s: int,
):
    while True:
        try:
            idx, prompt = await queue.get()
        except asyncio.CancelledError:
            return

        payload = build_payload(model, system_prompt, prompt, temperature, top_p, max_tokens)
        data, err = await post_with_retries(session, url, headers, payload, timeout_s)

        record = {
            "ts": now_ts(),
            "provider": "hyperbolic",
            "model": model,
            "prompt": prompt,
            "answer": "",
            "raw": {},
            "error": None,
        }

        if err:
            record["error"] = err
        else:
            record["raw"] = (data or {})
            record["answer"] = extract_answer(data or {})

        line = json.dumps(record, ensure_ascii=False)
        async with lock:
            out_f.write(line + "\n")
            out_f.flush()

        queue.task_done()

async def run_ingest(
    prompts_path: Path,
    outdir: Path,
    api_key: str,
    system_prompt: Optional[str],
    temperature: float,
    top_p: float,
    max_tokens: Optional[int],
    concurrency: int,
    timeout_s: int,
) -> Path:
    ensure_outdir(outdir)
    prompts = read_prompts(prompts_path)
    print(f"Loaded {len(prompts)} prompts")
    print(f"Provider=hyperbolic Model={HYPERBOLIC_MODEL}")

    out_path = outdir / f"ingest_{stamp()}.ndjson"
    queue: "asyncio.Queue[Tuple[int, str]]" = asyncio.Queue()
    for i, p in enumerate(prompts):
        queue.put_nowait((i, p))

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    endpoint = HYPERBOLIC_BASE  # fixed

    connector = aiohttp.TCPConnector(limit=concurrency * 2, ssl=False)
    async with aiohttp.ClientSession(connector=connector) as session:
        lock = asyncio.Lock()
        with out_path.open("w", encoding="utf-8", newline="\n") as out_f:
            tasks = []
            for w in range(concurrency):
                tasks.append(asyncio.create_task(worker(
                    name=f"w{w+1}",
                    queue=queue,
                    session=session,
                    url=endpoint,
                    headers=headers,
                    model=HYPERBOLIC_MODEL,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    out_f=out_f,
                    lock=lock,
                    timeout_s=timeout_s,
                )))
            await queue.join()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    print(f"Writing NDJSON -> {out_path}")
    print("Done.")
    return out_path

# ----------------- CLI -----------------

def parse_args():
    p = argparse.ArgumentParser(description="Ingest prompts via Hyperbolic and save NDJSON")
    p.add_argument("--prompts", required=True, help="Path to prompts.txt")
    p.add_argument("--out", default="./out", help="Output directory (default: ./out)")
    p.add_argument("--system-prompt", default=None, help="Optional system prompt")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--timeout", type=int, default=60)
    return p.parse_args()

def main():
    load_dotenv()
    args = parse_args()

    api_key = os.getenv(HYPERBOLIC_API_KEY_ENV, "").strip()
    if not api_key:
        print(f"ERROR: No Hyperbolic API key found. Set {HYPERBOLIC_API_KEY_ENV}.", file=sys.stderr)
        sys.exit(2)

    prompts_path = Path(args.prompts)
    outdir = Path(args.out)

    try:
        asyncio.run(run_ingest(
            prompts_path=prompts_path,
            outdir=outdir,
            api_key=api_key,
            system_prompt=args.system_prompt,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            timeout_s=args.timeout,
        ))
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)

if __name__ == "__main__":
    main()
