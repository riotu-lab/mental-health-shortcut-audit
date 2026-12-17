import os
import json
import time
import logging
import requests
import backoff
import re
from requests.exceptions import ReadTimeout, ConnectTimeout, ConnectionError

# === Config ===
API_URL     = "http://localhost:8000/v1/chat/completions"
MODEL_NAME  = "c4ai-command-r-plus-08-2024"
OUTPUT_PATH = "augmented_normal.jsonl"
RETRY_DELAY = 5            # seconds between retries
TARGET_NEW  = 150_000      # total number of new examples desired

# Prompt to generate normal, calm social‐media–style posts
PROMPT = (
    "Generate concise social-media style posts reflecting a normal, calm mental state. "
    "Each post should be 10–20 words and avoid extreme emotions or clinical language.\n\n"
    "Respond **only** with valid JSON, no extra text:\n"
    '{ "text": "<your generated post here>", "status": "normal" }'
)

def already_done(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)

def save_one(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def clean_unicode_escapes(s: str) -> str:
    try:
        return s.encode("utf-8").decode("unicode_escape", errors="ignore")
    except:
        return re.sub(r'\\u(?![0-9A-Fa-f]{4})', "", s)

@backoff.on_exception(
    backoff.expo,
    (ReadTimeout, ConnectTimeout, ConnectionError),
    max_tries=5,
    factor=2
)
def send_request_streaming() -> dict:
    # A proper system message so the model emits JSON
    messages = [
        {
            "role": "system",
            "content": (
                "You are a JSON-only generator of calm, normal, social-media style posts. "
                "When asked, output exactly one JSON object with keys 'text' and 'status'."
            )
        },
        {
            "role": "user",
            "content": PROMPT
        }
    ]
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 128,
        "stream": True,
        "timeout": 30,
        "stop": ["}"]   # stop right after the closing brace
    }

    resp = requests.post(API_URL, json=payload, stream=True, timeout=30)
    resp.raise_for_status()

    full = ""
    for line in resp.iter_lines():
        if not line:
            continue
        chunk = line.decode("utf-8", errors="ignore")
        if chunk.startswith("data: "):
            chunk = chunk[len("data: "):]
        if chunk.strip() in ("[DONE]", ""):
            break
        try:
            full += json.loads(chunk)["choices"][0]["delta"].get("content", "")
        except:
            continue

    raw = clean_unicode_escapes(full)
    # stop ate the '}', so append it back
    raw = raw.strip() + "}"

    start = raw.find("{")
    if start < 0:
        raise ValueError(f"No JSON found in output: {raw[:50]!r}")
    cand = raw[start:]

    try:
        out = json.loads(cand)
    except json.JSONDecodeError:
        # strip malformed \u escapes then parse
        clean = re.sub(r'\\u(?![0-9A-Fa-f]{4})', "", cand)
        out = json.loads(clean)

    # Validate schema
    if not isinstance(out, dict) or out.get("status") != "normal" or "text" not in out:
        raise ValueError(f"Invalid response schema: {out}")
    return out

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )

    done = already_done(OUTPUT_PATH)
    to_go = TARGET_NEW - done
    logging.info(f"Already generated {done}. Need {to_go} more.")

    for i in range(to_go):
        try:
            new_ex = send_request_streaming()
        except Exception as e:
            logging.warning(f"Call #{done + i} failed: {e}. Using empty fallback.")
            new_ex = {"text": "", "status": "normal"}

        save_one(OUTPUT_PATH, new_ex)

        if (i + 1) % 1000 == 0:
            logging.info(f"Generated {i + 1}/{to_go} new posts.")

    logging.info("All done! Output in %s", OUTPUT_PATH)

if __name__ == "__main__":
    main()




