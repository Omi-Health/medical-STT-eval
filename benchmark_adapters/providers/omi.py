"""The ordinary regional Omi Medical batch API with inline and asynchronous delivery."""

import gzip
import time
from urllib.parse import urljoin, urlsplit

import requests

from ..core import model_identity, text_field

HOSTS = {"api.omi.health", "api.eu.omi.health", "api.us.omi.health"}


def settings(mode, env):
    from ..core import base_request

    return base_request("omi", mode, env)


def run(cfg, wire, arc, env):
    if (arc.root / "result.body.gz").exists():
        return
    headers = {"Authorization": "Bearer " + env["OMI_API_KEY"]}
    body = arc.request(
        "submit",
        "POST",
        cfg["endpoint"],
        headers=headers,
        files={"file": ("audio.wav", wire, "audio/wav")},
        data=cfg["parameters"],
    )
    if "text" in body:
        arc.put("result.body.gz", arc.get("submit.body.gz"))
        return
    url = urljoin(cfg["endpoint"], body["poll_url"])
    if urlsplit(url).scheme != "https" or urlsplit(url).hostname not in HOSTS:
        raise ValueError("unknown Omi job host")
    limit = time.monotonic() + 7200
    while time.monotonic() < limit:
        reply = requests.get(
            url,
            params={"wait": 20, "include_result": "true"},
            headers=headers,
            timeout=45,
        )
        reply.raise_for_status()
        state = reply.json()
        if state["status"] == "failed":
            raise RuntimeError("Omi job failed; paid submission stays recorded")
        if state["status"] != "succeeded":
            time.sleep(1)
            continue
        result = state["result"]
        if result.get("content") is not None:
            import json

            arc.put(
                "result.body.gz",
                gzip.compress(
                    json.dumps(result["content"], ensure_ascii=False).encode(), mtime=0
                ),
            )
        else:
            # Signed storage URLs are ephemeral. Keep their bytes private and send API auth only to Omi.
            address = urljoin(url, result["download_url"])
            dest = urlsplit(address)
            if dest.scheme != "https" or not dest.hostname:
                raise ValueError("invalid Omi result download URL")
            arc.request(
                "result",
                "GET",
                address,
                headers=headers if dest.hostname in HOSTS else {},
            )
        return
    raise TimeoutError("replay the saved Omi job receipt to resume polling")


def extract(cfg, arc):
    data = arc.body("result")
    return text_field(data), model_identity(data, cfg["model"])
