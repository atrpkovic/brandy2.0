# analyze.py
# Read NDJSON answers, detect brand mentions (aliases + cited domains), optional sentiment via Hyperbolic LLM, write CSV.

import argparse
import csv
import json
import os
import re
import sys
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

import aiohttp

# ------------------ Config ------------------

DEFAULT_OUT_DIR = "."
DEFAULT_HYPERBOLIC_BASE = "https://api.hyperbolic.xyz/v1/chat/completions"
DEFAULT_HYPERBOLIC_MODEL = "meta-llama/Meta-Llama-3-70B-Instruct"
LLM_CONCURRENCY = int(os.getenv("LLM_CONCURRENCY", "3"))

# ------------------ Utilities ------------------

def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def is_probably_url(s: str) -> bool:
    try:
        u = urlparse(s)
        return bool(u.scheme and u.netloc)
    except Exception:
        return False

def extract_urls(text: str) -> List[str]:
    if not text:
        return []
    # Very forgiving URL regex
    urls = re.findall(r'https?://[^\s)>\]"}]+', text, flags=re.I)
    return urls

def domain_of(url: str) -> Optional[str]:
    try:
        u = urlparse(url)
        host = (u.netloc or "").lower()
        if host.startswith("www."):
            host = host[4:]
        return host or None
    except Exception:
        return None

# ------------------ IO: brands & ndjson ------------------

def load_brands(path: Path) -> Dict[str, List[str]]:
    """
    brands.json shape:
      {
        "prioritytire.com": ["priority tire","prioritytire","prioritytire.com"],
        "tiremart.com": ["tire mart","tiremart","tiremart.com"]
      }
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, List[str]] = {}
    for dom, aliases in raw.items():
        dom_l = dom.lower().strip()
        # normalize alias list (include the bare domain as alias)
        ali = [a.lower() for a in ([dom_l] + (aliases or []))]
        # also include domain without TLD if helpful (optional)
        rootish = dom_l.split(".")[0]
        if rootish and rootish not in ali:
            ali.append(rootish)
        out[dom_l] = ali
    return out

def _try_json(line: str) -> Optional[dict]:
    try:
        return json.loads(line)
    except Exception:
        return None

def _read_ndjson_file(path: Path) -> Iterable[dict]:
    """
    Read a single NDJSON file forgivingly:
    - utf-8-sig (BOM) -> default
    - fallback to utf-16 if needed
    """
    # Try utf-8-sig first
    try:
        with path.open("r", encoding="utf-8-sig") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                obj = _try_json(ln)
                if obj is not None:
                    yield obj
                # else silently skip malformed lines
            return
    except UnicodeError:
        pass

    # Fallback to utf-16
    try:
        with path.open("r", encoding="utf-16") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                obj = _try_json(ln)
                if obj is not None:
                    yield obj
    except Exception:
        return

def _extract_text_from_choice(obj: dict) -> Optional[str]:
    """
    Support OpenAI-like {choices:[{message:{content:"..."}}]} or {choices:[{text:"..."}]}
    """
    try:
        choices = obj.get("choices")
        if isinstance(choices, list) and choices:
            ch0 = choices[0]
            # chat-style
            msg = ch0.get("message")
            if isinstance(msg, dict):
                c = msg.get("content")
                if isinstance(c, str) and c.strip():
                    return c.strip()
            # completions-style
            t = ch0.get("text")
            if isinstance(t, str) and t.strip():
                return t.strip()
    except Exception:
        pass
    return None

def coerce_answer(obj: dict) -> Optional[Tuple[str, str]]:
    """
    Try to extract (prompt, answer) from many shapes.
    Returns None if not found.
    """
    # 1) Simple shape
    prompt = obj.get("prompt") or obj.get("question") or obj.get("query")
    answer = (
        obj.get("answer")
        or obj.get("text")
        or obj.get("content")
        or obj.get("output")
        or obj.get("response")
        or _extract_text_from_choice(obj)
    )

    # 2) Some people store the whole API response in "raw"
    if not answer and isinstance(obj.get("raw"), dict):
        raw = obj["raw"]
        answer = (
            raw.get("answer")
            or raw.get("text")
            or raw.get("content")
            or _extract_text_from_choice(raw)
        )

    # 3) Another common nest: obj["result"] or obj["data"]
    for k in ("result", "data"):
        if not answer and isinstance(obj.get(k), dict):
            answer = (
                obj[k].get("answer")
                or obj[k].get("text")
                or obj[k].get("content")
                or _extract_text_from_choice(obj[k])
            )

    if isinstance(prompt, str) and isinstance(answer, str) and answer.strip():
        return (prompt.strip(), answer.strip())

    # Final attempt: if there is ANY string field that looks like an answer
    if not prompt:
        prompt = obj.get("q") or obj.get("input") or obj.get("title")
        if isinstance(prompt, str):
            prompt = prompt.strip()
    if not answer and isinstance(obj.get("message"), str):
        answer = obj["message"].strip()

    if isinstance(prompt, str) and isinstance(answer, str) and answer.strip():
        return (prompt, answer)

    return None

def load_ndjson_any(glob_pattern: str) -> List[Tuple[str, str]]:
    """
    Accepts either a file path or a glob. Loads all matching files.
    Returns list of (prompt, answer).
    """
    matches: List[Path] = []
    p = Path(glob_pattern)
    if p.exists() and p.is_file():
        matches = [p]
    else:
        matches = [Path(s) for s in Path().glob(glob_pattern)]

    answers: List[Tuple[str, str]] = []
    for fp in matches:
        for obj in _read_ndjson_file(fp):
            pair = coerce_answer(obj)
            if pair:
                answers.append(pair)
    return answers

# ------------------ Brand matching ------------------

def find_brand_mentions(answer_text: str,
                        brands: Dict[str, List[str]]) -> Tuple[List[Tuple[str, str, int]], List[str]]:
    """
    Returns:
      mentions: list of (brand_domain, mention_type, position)
      cited_domains: list of unique domains from answer_text URLs
    mention_type in {"text_alias","citation_url"}
    """
    text_lc = (re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", answer_text))).lower()

    # Gather cited domains
    urls = extract_urls(answer_text)
    cited_domains: List[str] = []
    seen_cited = set()
    for u in urls:
        d = domain_of(u)
        if d and d not in seen_cited:
            seen_cited.add(d)
            cited_domains.append(d)

    # Mentions
    mentions: List[Tuple[str, str, int]] = []
    pos_counter: Dict[str, int] = {}

    for dom, aliases in brands.items():
        hit = False

        # alias hit
        for a in aliases:
            if a and a.lower() in text_lc:
                pos_counter[dom] = pos_counter.get(dom, 0) + 1
                mentions.append((dom, "text_alias", pos_counter[dom]))
                hit = True
                break

        # cited domain hit (exact host match)
        if dom in cited_domains:
            pos_counter[dom] = pos_counter.get(dom, 0) + 1
            mentions.append((dom, "citation_url", pos_counter[dom]))
            hit = True

        # also consider root-only contains (optional, conservative)
        # e.g., if dom is "prioritytire.com" and cited "blog.prioritytire.com"
        if not hit:
            for cd in cited_domains:
                if cd.endswith("." + dom) or dom.endswith("." + cd):
                    pos_counter[dom] = pos_counter.get(dom, 0) + 1
                    mentions.append((dom, "citation_url", pos_counter[dom]))
                    break

    # deduplicate (dom, type, pos)
    seen = set()
    deduped: List[Tuple[str, str, int]] = []
    for m in mentions:
        if m not in seen:
            seen.add(m)
            deduped.append(m)

    return deduped, cited_domains

# ------------------ Sentiment ------------------

SENTIMENT_SYSTEM = (
    "You are a brand sentiment scorer. "
    "Given a brand and an answer text, return a single integer from 0 to 100. "
    "0 = extremely negative (fraudulent, untrustworthy, avoid), "
    "100 = extremely positive (highly trustworthy, strongly recommended). "
    "Return ONLY the integer number."
)

async def score_sentiment_llm_hyperbolic(session: aiohttp.ClientSession,
                                         base_url: str,
                                         api_key: str,
                                         model: str,
                                         brand_domain: str,
                                         answer: str) -> Optional[int]:
    """
    Call Hyperbolic chat completions API and parse a single integer 0..100.
    """
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SENTIMENT_SYSTEM},
            {"role": "user", "content": f"Brand: {brand_domain}\nAnswer:\n{answer}"}
        ],
        "temperature": 0.2,
        "top_p": 0.9,
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        async with session.post(base_url, headers=headers, json=payload, timeout=60) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
            # Hyperbolic is OpenAI-compatible
            # Expect choices[0].message.content
            content = None
            try:
                content = data["choices"][0]["message"]["content"]
            except Exception:
                pass
            if not content or not isinstance(content, str):
                return None
            m = re.search(r"\b(\d{1,3})\b", content)
            if not m:
                return None
            val = int(m.group(1))
            # clamp 0..100
            if val < 0: val = 0
            if val > 100: val = 100
            return val
    except Exception:
        return None

async def score_many_sentiments_llm(pairs: List[Tuple[str, str, str]]) -> Dict[Tuple[str, str, str], Optional[int]]:
    """
    pairs: list of (brand_domain, prompt, answer)
    returns dict keyed by same tuple -> sentiment int or None
    Uses Hyperbolic creds from env.
    """
    api_key = os.getenv("HYPERBOLIC_API_KEY")
    if not api_key:
        print("WARNING: HYPERBOLIC_API_KEY is not set; LLM sentiment will be None.")
        return {p: None for p in pairs}

    base_url = os.getenv("HYPERBOLIC_BASE", DEFAULT_HYPERBOLIC_BASE)
    model = os.getenv("HYPERBOLIC_MODEL", DEFAULT_HYPERBOLIC_MODEL)

    sem = asyncio.Semaphore(LLM_CONCURRENCY)
    results: Dict[Tuple[str, str, str], Optional[int]] = {}

    async with aiohttp.ClientSession() as session:
        async def worker(b: str, q: str, a: str):
            async with sem:
                val = await score_sentiment_llm_hyperbolic(session, base_url, api_key, model, b, a)
                results[(b, q, a)] = val

        tasks = [asyncio.create_task(worker(b, q, a)) for (b, q, a) in pairs]
        await asyncio.gather(*tasks)

    return results

# ------------------ CSV ------------------

def write_csv(rows: List[List[str]], out: Path) -> Path:
    """
    If `out` is a directory, we create a file within it.
    If `out` ends with .csv, we write exactly to that path.
    """
    if out.suffix.lower() == ".csv":
        out.parent.mkdir(parents=True, exist_ok=True)
        out_path = out
    else:
        out.mkdir(parents=True, exist_ok=True)
        out_path = out / f"analysis_{stamp()}.csv"

    header = [
        "ts", "engine", "prompt", "brand_domain", "mention_type",
        "position", "sentiment", "cited_domains"
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)
    return out_path

# ------------------ Main ------------------

def parse_args():
    p = argparse.ArgumentParser(description="Analyze NDJSON answers -> brand mentions CSV")
    p.add_argument("--ndjson", required=True,
                   help="Path to NDJSON file or a glob (e.g., .\\out\\ingest_*.ndjson)")
    p.add_argument("--brands", required=True, help="Path to brands.json")
    p.add_argument("--out", default=DEFAULT_OUT_DIR,
                   help="Output CSV file path or an output directory")
    p.add_argument("--sentiment", choices=["fast", "llm"], default="fast",
                   help="Use 'fast' (no LLM) or 'llm' (Hyperbolic)")
    return p.parse_args()

async def main_async():
    args = parse_args()

    # Load answers
    pairs = load_ndjson_any(args.ndjson)  # list of (prompt, answer)
    print(f"Loaded {len(pairs)} answers from", end=" ")
    if any(ch in args.ndjson for ch in "*?[]"):
        print(f"glob '{args.ndjson}'")
    else:
        print(f"1 NDJSON file(s)")

    # Load brands
    brands = load_brands(Path(args.brands))
    print(f"Loaded {len(brands)} brand keys")

    # Prepare rows
    rows: List[List[str]] = []
    engine = "api"  # generic label

    # For LLM sentiment, queue brand occurrences
    llm_needed: List[Tuple[str, str, str]] = []  # (brand_domain, prompt, answer)

    for (prompt, answer) in pairs:
        mentions, cited = find_brand_mentions(answer, brands)
        if not mentions:
            continue
        for (brand_domain, mention_type, position) in mentions:
            if args.sentiment == "llm":
                llm_needed.append((brand_domain, prompt, answer))
            # placeholder; fill later if llm
            rows.append([
                ts(), engine, prompt, brand_domain, mention_type, position, "", ";".join(cited)
            ])

    if args.sentiment == "llm" and rows:
        print(f"Sentiment: LLM via Hyperbolic ({os.getenv('HYPERBOLIC_MODEL', DEFAULT_HYPERBOLIC_MODEL)}) | Concurrency={LLM_CONCURRENCY}")
        scores = await score_many_sentiments_llm(llm_needed)
        # fill scores back
        idx = 0
        for i in range(len(rows)):
            if rows[i][6] != "":  # sentiment already set (shouldn't happen)
                continue
            b, q, a = llm_needed[idx]
            val = scores.get((b, q, a))
            rows[i][6] = "" if val is None else str(val)
            idx += 1
    else:
        print("Sentiment: FAST (no LLM) -> blank scores")

    out_path = write_csv(rows, Path(args.out))
    print(f"Saved: {out_path} ({len(rows)} row{'s' if len(rows)!=1 else ''})")

def main():
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)

if __name__ == "__main__":
    main()
