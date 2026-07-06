#!/usr/bin/env python3
"""
Compare image understanding: minimal direct image+question vs Pi-style payload.

Usage:
  OPENCODE_API_KEY=... python3 compare-image-prompts.py \\
    --image /path/to.png \\
    --question "这个图片里面有什么批注内容"

Optional:
  --system-file /path/to/system.txt   Full Pi system prompt (export from payload log)
  --model qwen3.7-plus
  --base-url https://opencode.ai/zen/go
  --thinking-budget 16384
  --no-thinking
  --out-dir ./image-prompt-compare
  --dry-run                           Build request JSON only, skip API calls
  --api-key-file PATH                 Read API key from file or auth.json
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path


def load_api_key(explicit_file: str | None) -> str:
    if explicit_file:
        raw = Path(explicit_file).expanduser().resolve().read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            parsed = json.loads(raw)
            if isinstance(parsed.get("key"), str):
                return parsed["key"]
            if isinstance(parsed.get("apiKey"), str):
                return parsed["apiKey"]
            for provider in ("opencode-go", "opencode"):
                cred = parsed.get(provider)
                if isinstance(cred, dict) and cred.get("type") == "api_key" and cred.get("key"):
                    return cred["key"]
        return raw

    from_env = os.environ.get("OPENCODE_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    if from_env:
        return from_env

    auth_path = Path(os.environ.get("PI_AUTH_FILE", Path.home() / ".pi/agent/auth.json"))
    if auth_path.is_file():
        try:
            auth = json.loads(auth_path.read_text(encoding="utf-8"))
            for provider in ("opencode-go", "opencode"):
                cred = auth.get(provider)
                if isinstance(cred, dict) and cred.get("type") == "api_key" and cred.get("key"):
                    return cred["key"]
        except (OSError, json.JSONDecodeError):
            pass
    return ""


def load_image_base64(image_path: str) -> tuple[str, str, str]:
    abs_path = str(Path(image_path).expanduser().resolve())
    data_bytes = Path(abs_path).read_bytes()
    lower = abs_path.lower()
    if lower.endswith((".jpg", ".jpeg")):
        mime_type = "image/jpeg"
    elif lower.endswith(".gif"):
        mime_type = "image/gif"
    elif lower.endswith(".webp"):
        mime_type = "image/webp"
    else:
        mime_type = "image/png"
    return abs_path, mime_type, base64.b64encode(data_bytes).decode("ascii")


def default_pi_system_prompt() -> str:
    return f"""You are an expert coding assistant operating inside pi, a coding agent harness. You help users by reading files, executing commands, editing code, and writing new files.

Available tools:
- read: Read file contents
- bash: Execute bash commands (ls, grep, find, etc.)
- edit: Make precise file edits with exact text replacement, including multiple disjoint edits in one call
- write: Create or overwrite files

Guidelines:
- Use read to examine files instead of cat or sed.
- Be concise in your responses
- Show file paths clearly when working with files

Current date: {date.today().isoformat()}
Current working directory: {os.getcwd()}"""


def pi_tools() -> list[dict]:
    return [
        {
            "name": "read",
            "description": (
                "Read the contents of a file. Supports text files and images "
                "(jpg, png, gif, webp, bmp). Images are sent as attachments."
            ),
            "eager_input_streaming": True,
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to read (relative or absolute)",
                    }
                },
                "required": ["path"],
            },
        },
        {
            "name": "bash",
            "description": "Execute a bash command in the current working directory.",
            "eager_input_streaming": True,
            "input_schema": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
        {
            "name": "edit",
            "description": "Edit a single file using exact text replacement.",
            "eager_input_streaming": True,
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "edits": {"type": "array"},
                },
                "required": ["path", "edits"],
            },
        },
        {
            "name": "write",
            "description": "Write content to a file.",
            "eager_input_streaming": True,
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    ]


def build_thinking(thinking: bool, budget: int) -> dict:
    if not thinking:
        return {}
    return {
        "thinking": {
            "type": "enabled",
            "budget_tokens": budget,
            "display": "summarized",
        }
    }


def build_clean_payload(
    *,
    model: str,
    question: str,
    mime_type: str,
    data: str,
    thinking: bool,
    thinking_budget: int,
) -> dict:
    payload = {
        "model": model,
        "max_tokens": 8192,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": mime_type, "data": data},
                    },
                ],
            }
        ],
    }
    payload.update(build_thinking(thinking, thinking_budget))
    return payload


def build_pi_payload(
    *,
    model: str,
    question: str,
    image_abs: str,
    mime_type: str,
    data: str,
    system_prompt: str,
    thinking: bool,
    thinking_budget: int,
) -> dict:
    tool_use_id = "toolu_test_read_image"
    payload = {
        "model": model,
        "max_tokens": 65536,
        "stream": False,
        "system": [{"type": "text", "text": system_prompt}],
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": f"{image_abs} {question}"}],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "The user is asking me to read an image file. Let me read the image first.",
                    },
                    {
                        "type": "tool_use",
                        "id": tool_use_id,
                        "name": "read",
                        "input": {"path": image_abs},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": [
                            {"type": "text", "text": f"Read image file [{mime_type}]"},
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": mime_type, "data": data},
                            },
                        ],
                        "is_error": False,
                    }
                ],
            },
        ],
        "tools": pi_tools(),
    }
    payload.update(build_thinking(thinking, thinking_budget))
    return payload


def extract_text_from_response(response_json: dict) -> str:
    parts: list[str] = []
    for block in response_json.get("content") or []:
        if block.get("type") == "text" and block.get("text"):
            parts.append(block["text"])
        if block.get("type") == "thinking" and block.get("thinking"):
            parts.append(f"[thinking]\n{block['thinking']}")
    return "\n\n".join(parts).strip()


def api_request_headers(api_key: str) -> dict[str, str]:
    return {
        "content-type": "application/json",
        "accept": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "anthropic-dangerous-direct-browser-access": "true",
        # Cloudflare 1010 blocks Python-urllib's default User-Agent.
        "user-agent": "pi-compare-image-prompts/1.0",
    }


def call_messages_api(*, base_url: str, api_key: str, payload: dict) -> dict:
    url = f"{base_url.rstrip('/')}/v1/messages"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers=api_request_headers(api_key),
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            text = resp.read().decode("utf-8")
            status = resp.status
    except urllib.error.HTTPError as err:
        text = err.read().decode("utf-8", errors="replace")
        status = err.code
        if status == 403 and "1010" in text:
            raise RuntimeError(
                f"HTTP {status}: Cloudflare blocked this request (error 1010). "
                "OpenCode Go rejects Python-urllib's default User-Agent. "
                "Update to the latest compare-image-prompts.py, or use the Node .mjs script, "
                "or set a browser-like user-agent header."
            ) from err
        try:
            detail = json.loads(text)
        except json.JSONDecodeError:
            detail = text[:800]
        raise RuntimeError(f"HTTP {status}: {detail}") from err

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as err:
        raise RuntimeError(f"Non-JSON response ({status}): {text[:500]}") from err

    if status >= 400:
        raise RuntimeError(f"HTTP {status}: {json.dumps(parsed)[:800]}")
    return parsed


def run_case(name: str, payload: dict, ctx: dict) -> dict:
    out_dir = Path(ctx["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_base = out_dir / name

    print(f"\n=== {name} ===")
    print(
        f"messages: {len(payload.get('messages') or [])}, "
        f"system: {'yes' if payload.get('system') else 'no'}, "
        f"tools: {len(payload.get('tools') or [])}"
    )

    request_path = out_base.with_suffix(".request.json")
    request_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if ctx["dry_run"]:
        print(f"dry-run: wrote {request_path}")
        return {"name": name, "elapsed_ms": 0, "answer": "", "usage": None}

    import time

    started = time.time()
    response = call_messages_api(base_url=ctx["base_url"], api_key=ctx["api_key"], payload=payload)
    elapsed_ms = int((time.time() - started) * 1000)
    answer = extract_text_from_response(response)

    out_base.with_suffix(".response.json").write_text(
        json.dumps(response, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    out_base.with_suffix(".answer.txt").write_text(answer + "\n", encoding="utf-8")

    print(f"elapsed: {elapsed_ms}ms")
    print(f"usage: {json.dumps(response.get('usage') or {})}")
    preview = answer[:600] + ("..." if len(answer) > 600 else "")
    print(f"answer preview:\n{preview}")

    return {"name": name, "elapsed_ms": elapsed_ms, "answer": answer, "usage": response.get("usage")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare clean vs Pi-style image prompts")
    parser.add_argument("--image", required=True, help="Path to image file")
    parser.add_argument("--question", required=True, help="User question about the image")
    parser.add_argument("--system-file", default="", help="Pi system prompt text file")
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--base-url", default="https://opencode.ai/zen/go")
    parser.add_argument("--thinking-budget", type=int, default=16384)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--out-dir", default="./image-prompt-compare")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--api-key-file", default="", help="API key file or auth.json path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = load_api_key(args.api_key_file or None)
    if not api_key and not args.dry_run:
        print(
            "Set OPENCODE_API_KEY, ~/.pi/agent/auth.json, --api-key-file, or pass --dry-run.",
            file=sys.stderr,
        )
        return 1

    image_abs, mime_type, data = load_image_base64(args.image)
    if args.system_file:
        system_prompt = Path(args.system_file).expanduser().resolve().read_text(encoding="utf-8")
    else:
        system_prompt = default_pi_system_prompt()

    ctx = {
        "base_url": args.base_url,
        "api_key": api_key,
        "out_dir": args.out_dir,
        "dry_run": args.dry_run,
    }
    shared = {
        "model": args.model,
        "question": args.question,
        "image_abs": image_abs,
        "mime_type": mime_type,
        "data": data,
        "thinking": not args.no_thinking,
        "thinking_budget": args.thinking_budget,
    }

    clean = build_clean_payload(
        model=shared["model"],
        question=shared["question"],
        mime_type=shared["mime_type"],
        data=shared["data"],
        thinking=shared["thinking"],
        thinking_budget=shared["thinking_budget"],
    )
    pi_payload = build_pi_payload(**shared, system_prompt=system_prompt)

    results = [
        run_case("clean", clean, ctx),
        run_case("pi-style", pi_payload, ctx),
    ]

    summary = {
        "image": image_abs,
        "question": args.question,
        "model": args.model,
        "thinking": not args.no_thinking,
        "thinking_budget": args.thinking_budget,
        "system_file": args.system_file or None,
        "results": results,
    }
    summary_path = Path(args.out_dir) / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\nDone. Artifacts in {Path(args.out_dir).resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as err:
        print(err, file=sys.stderr)
        raise SystemExit(1) from err
