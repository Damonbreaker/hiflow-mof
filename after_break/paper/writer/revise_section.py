#!/usr/bin/env python3
"""Send one markdown section to the local writing model.

Start the server first: bash after_break/paper/writer/serve.sh
The model is told to keep every number, equation, citation, and claim.
It writes the revision to a new file and leaves the source untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

SYSTEM = """You revise academic prose. Keep every number, equation, citation, file path, and claim exactly as given. Do not add a result, a material, or a property the source does not state. Do not say the generated crystal has the requested energy. If a sentence is already precise, leave it. Return only the revised markdown, with no preface."""


def revise(text: str, port: int, max_tokens: int) -> str:
    body = {
        "model": "qwen2.5-32b-instruct",
        "temperature": 0.3,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": text},
        ],
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    # The workstation HTTP proxy cannot reach this machine's own server.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=600) as response:
            payload = json.load(response)
    except urllib.error.URLError as exc:
        raise SystemExit(
            f"Cannot reach the writer on port {port}. Start serve.sh first. ({exc})"
        ) from exc
    return payload["choices"][0]["message"]["content"].strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args()
    text = args.source.read_text()
    revised = revise(text, args.port, args.max_tokens)
    destination = args.out or args.source.with_suffix(args.source.suffix + ".revised.md")
    destination.write_text(revised)
    print(destination)


if __name__ == "__main__":
    main()
