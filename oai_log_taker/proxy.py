#!/usr/bin/env python3
"""
Local OpenAI proxy for chat completions with dual tracing.

Behavior
--------
- Listens on: http://127.0.0.1:8001
- Accepts:    POST /v1/chat/completions  and  POST /chat/completions
- Calls OpenAI via official Python SDK (OpenAI(api_key=OPENAI_API_KEY)).
- For each request, writes TWO JSONL files (per proxy run):

  1) raw_trace_<timestamp>.jsonl
     - One line per request:
       {
         "timestamp": <float>,
         "path": "/v1/chat/completions",
         "body": { ...full request JSON... },
         "response": { ...full response JSON... },
         "status_code": 200,
         "session_id": <int>
       }

  2) trace_<timestamp>.jsonl
     - One line per request:
       {
         "timestamp": <float>,
         "input": "<flattened messages including system + user>",
         "output": "<assistant text>",
         "session_id": <int>
       }

Assumptions
-----------
- You have OPENAI_API_KEY set to your real key.
- Your client base_url is usually:
    base_url = "http://127.0.0.1:8001/v1"
"""

import json
import os
import time
from datetime import datetime
from typing import Any, Dict, Optional

from flask import Flask, request, Response
from openai import OpenAI

# ====== Config ======

UPSTREAM_API_KEY = os.environ.get("OPENAI_API_KEY")
if not UPSTREAM_API_KEY:
    raise SystemExit(
        "ERROR: Please set OPENAI_API_KEY to your real OpenAI API key."
    )

upstream_client = OpenAI(api_key=UPSTREAM_API_KEY)

TRACE_DIR =  "." #os.environ.get("OPENAI_PROXY_TRACE_DIR", ".")
os.makedirs(TRACE_DIR, exist_ok=True)

RUN_START_ISO = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

RAW_TRACE_PATH = os.path.join(TRACE_DIR, f"raw_trace_{RUN_START_ISO}.jsonl")
PROC_TRACE_PATH = os.path.join(TRACE_DIR, f"trace_{RUN_START_ISO}.jsonl")

SESSION_ID = int(time.time())

HOST = os.environ.get("OPENAI_PROXY_HOST", "127.0.0.1")
PORT = int(os.environ.get("OPENAI_PROXY_PORT", "8001"))

app = Flask(__name__)


# ====== Helpers: file writers ======

def write_raw_trace_line(
    ts: float,
    path: str,
    body: Optional[Dict[str, Any]],
    response: Dict[str, Any],
    status_code: int,
) -> None:
    record = {
        "timestamp": ts,
        "path": path,
        "body": body,
        "response": response,
        "status_code": status_code,
        "session_id": SESSION_ID,
    }
    with open(RAW_TRACE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_processed_trace_line(ts: float, input_str: str, output_str: str) -> None:
    record = {
        "timestamp": ts,
        "input": input_str,
        "output": output_str,
        "session_id": SESSION_ID,
    }
    with open(PROC_TRACE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ====== Helpers: extraction (now with system prompt) ======

def _flatten_content(content: Any) -> str:
    """Turn OpenAI-style `content` into plain text."""
    # Plain string
    if isinstance(content, str):
        return content

    # List of content blocks (for multi-part messages)
    if isinstance(content, list):
        texts = []
        for c in content:
            if isinstance(c, dict) and c.get("type") == "text":
                texts.append(c.get("text", ""))
        return "\n".join(texts)

    # Fallback: JSON repr
    try:
        return json.dumps(content, ensure_ascii=False)
    except Exception:
        return str(content)


def extract_input_string_with_system(body: Optional[Dict[str, Any]]) -> str:
    """
    Build a single input string that includes system + user + other messages.

    Format (example):
      system: ...
      
      user: ...
      
      assistant: ...
    """
    if not body:
        return ""

    # If chat-style messages exist, use them
    msgs = body.get("messages")
    if isinstance(msgs, list):
        parts = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role", "unknown")
            content = _flatten_content(m.get("content"))
            parts.append(f"{role}: {content}")
        if parts:
            return "\n\n".join(parts)

    # Legacy completions: prompt string
    if isinstance(body.get("prompt"), str):
        return body["prompt"]

    # Fallback: full JSON
    try:
        return json.dumps(body, ensure_ascii=False)
    except Exception:
        return ""


def extract_output_string(resp: Dict[str, Any]) -> str:
    """
    Extract assistant text from the response dict.
    """
    choices = resp.get("choices")
    if isinstance(choices, list) and choices:
        c0 = choices[0]
        msg = c0.get("message")
        if isinstance(msg, dict):
            content = _flatten_content(msg.get("content"))
            if content:
                return content

        if isinstance(c0.get("text"), str):
            return c0["text"]

    # Fallback: full JSON
    try:
        return json.dumps(resp, ensure_ascii=False)
    except Exception:
        return ""


# ====== Routes ======

@app.route("/ping", methods=["GET"])
def ping():
    return "pong\n", 200


# Handle both /v1/chat/completions and /chat/completions
@app.route("/v1/chat/completions", methods=["POST"])
@app.route("/chat/completions", methods=["POST"])
def chat_proxy():
    incoming_path = request.path  # for debug

    # Parse incoming JSON
    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict):
        return Response("Invalid JSON body\n", status=400)

    ts = time.time()
    input_str = extract_input_string_with_system(body)

    try:
        # Call upstream via official SDK
        upstream_resp = upstream_client.chat.completions.create(**body)
        resp_dict = upstream_resp.model_dump()
        status_code = 200
    except Exception as e:
        resp_dict = {"error": str(e)}
        status_code = 500

    output_str = extract_output_string(resp_dict)

    # Write both raw and processed traces
    write_raw_trace_line(ts, incoming_path, body, resp_dict, status_code)
    write_processed_trace_line(ts, input_str, output_str)

    # Debug log
    print(f"[proxy] POST {incoming_path} via SDK ({status_code})")

    resp_text = json.dumps(resp_dict, ensure_ascii=False)
    return Response(resp_text, status=status_code, mimetype="application/json")


# Catch-all for other paths
@app.route(
    "/", defaults={"path": ""}, methods=["GET", "POST", "PUT", "DELETE", "PATCH"]
)
@app.route("/<path:path>", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
def not_supported(path: str):
    return Response(
        "This proxy only handles POST /v1/chat/completions and /chat/completions\n",
        status=404,
    )


if __name__ == "__main__":
    print(f"OpenAI proxy starting on http://{HOST}:{PORT}")
    print(f"Raw trace file:   {RAW_TRACE_PATH}")
    print(f"Processed trace:  {PROC_TRACE_PATH}")
    print(f"Session ID:       {SESSION_ID}")
    app.run(host=HOST, port=PORT, debug=False)
