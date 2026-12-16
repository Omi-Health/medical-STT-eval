import base64
from functools import lru_cache
import json
import re
import threading
import time

import requests

from ..core import base_request, event_text, model_identity


def settings(mode, env):
    cfg = base_request("gemini", mode, env)
    project = env["VERTEX_EVAL_PROJECT"]
    if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", project):
        raise ValueError("invalid Vertex project")
    cfg["endpoint"] = cfg["endpoint"].format(project=project)
    return cfg


@lru_cache(maxsize=1)
def credentials():
    import google.auth
    return google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])[0]


token_lock = threading.Lock()


def run(cfg, audio, arc, env):
    from google.auth.transport.requests import Request
    if (arc.root / "result.body.gz").exists():
        return
    if not audio.startswith(b"fLaC"):
        raise ValueError("expected lossless FLAC")
    p = cfg["parameters"]
    parts = [{"text": p["instruction"]}, {"inlineData": {
        "mimeType": p["mimeType"], "data": base64.b64encode(audio).decode("ascii")}}]
    body = {"contents": [{"role": "user", "parts": parts}],
            "generationConfig": p["generationConfig"]}
    for attempt in range(5):
        with token_lock:
            cred = credentials()
            if not cred.valid:
                cred.refresh(Request())
            token = cred.token
        try:
            arc.request("result", "POST", cfg["endpoint"], json=body,
                        headers={"Authorization": "Bearer " + token})
            return
        except requests.HTTPError as exc:
            if exc.response.status_code != 429 or attempt == 4:
                raise
            retry_after = exc.response.headers.get("Retry-After", "")
            time.sleep(float(retry_after) if retry_after.isdecimal() else 2 ** (attempt + 1))


def extract(cfg, arc):
    body = arc.body("result")
    if not body.get("modelVersion"):
        raise ValueError("missing Gemini model identity")
    identity = model_identity(body, cfg["model"], field="modelVersion")
    candidates = body.get("candidates", [])
    if len(candidates) != 1 or candidates[0].get("finishReason") != "STOP":
        raise ValueError("incomplete Gemini response")
    parts = candidates[0]["content"]["parts"]
    reply = "".join(p["text"] for p in parts if "text" in p and not p.get("thought"))
    return event_text(json.loads(reply)["transcript"]), identity
