"""Stable request identity, durable private responses and offline extraction."""

from urllib.parse import urlsplit
import copy
import fcntl
import gzip
import hashlib
import importlib
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).parent
VENDORS = frozenset(
    "assemblyai deepgram elevenlabs google microsoft mistral omi openai reson8 soniox speechmatics".split()
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def condition(value=None):
    if value is None:
        return "standard"
    if value is True or value == "true":
        return "formatted"
    if isinstance(value, str) and value in ("literal", "formatted"):
        return value
    raise ValueError("dictation must be omitted, literal, formatted or true")


def provider(name):
    if name not in VENDORS:
        raise ValueError("unknown vendor")
    return importlib.import_module(f"benchmark_adapters.providers.{name}")


def base_request(name, mode, env):
    available = json.loads((ROOT / "recipes" / (name + ".json")).read_bytes())[
        "requests"
    ]
    if mode not in available:
        raise ValueError(f"{name} {mode} has no qualified capture transport")
    config = available[mode]
    if name == "microsoft":
        live = mode == "live"
        key = (
            "AZURE_FOUNDRY_SPEECH_ENDPOINT_2"
            if live
            else "AZURE_FOUNDRY_SPEECH_ENDPOINT"
        )
        host = urlsplit(env[key]).hostname or ""
        if not host.endswith((".azure.com", ".microsoft.com")):
            raise ValueError("invalid Azure Speech resource hostname")
        config["endpoint"] = config["endpoint"].format(
            azure_file_host=host,
            azure_live_host=host.replace(".openai.azure.com", ".services.ai.azure.com"),
        )
    if name == "omi":
        from .providers.omi import HOSTS

        host = env.get("OMI_EVAL_HOST", "api.us.omi.health")
        if host not in HOSTS:
            raise ValueError("invalid Omi Speech hostname")
        config["endpoint"] = config["endpoint"].format(omi_host=host)
    if name == "google":
        location = env.get("GOOGLE_EVAL_REGION", "us")
        if not location.replace("-", "").isalnum():
            raise ValueError("invalid Google Speech region")
        config["endpoint"] = config["endpoint"].format(region=location)
        config["location"] = location
    if name == "elevenlabs" and mode == "live":
        config["parameters"]["agent_id"] = env["ELEVEN_MEDICAL_BENCH_AGENT"]
    return config


def recipe(name, mode, dictation, env):
    rule = json.loads((ROOT / "recipes" / (name + ".json")).read_bytes())["modes"][mode]
    rule = (
        rule.get("natural", rule["standard"])
        if dictation == "natural"
        else rule[condition(dictation)]
    )
    if rule["status"] == "unsupported":
        raise ValueError(rule["note"])
    config = provider(name).settings(mode, env)
    config["parameters"] = merge(config["parameters"], rule["override"])
    if mode == "live":
        from .stream import protocol

        config["transport"] = protocol(config)
    return config


def atomic(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


class Archive:
    """Retain responses before parsing. A parser or model-check failure can be replayed offline."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)

    def put(self, name, data):
        atomic(self.root / name, data)

    def get(self, name):
        return (self.root / name).read_bytes()

    def request(self, label, method, url, **kwargs):
        saved = self.root / (label + ".body.gz")
        if saved.exists():
            return json.loads(gzip.decompress(saved.read_bytes()))
        intent = self.root / (label + ".sent")
        if method == "POST":
            if intent.exists() and (self.root / (label + ".error.gz")).exists():
                http = json.loads(self.get(label + ".http.json"))
                if http["status"] in {401, 403, 429}:
                    attempt = str(time.time_ns())
                    for filename in (
                        label + ".error.gz",
                        label + ".http.json",
                        intent.name,
                    ):
                        old = self.root / filename
                        old.rename(self.root / (attempt + "-" + filename))
            if intent.exists():
                raise RuntimeError(
                    f"{label} already submitted without a saved success; reconcile before retry"
                )
            self.put(intent.name, datetime.now(timezone.utc).isoformat().encode())
        response = requests.request(method, url, timeout=(20, 1200), **kwargs)
        info = {
            "status": response.status_code,
            "received_utc": datetime.now(timezone.utc).isoformat(),
            "request_id": response.headers.get("x-request-id")
            or response.headers.get("dg-request-id"),
        }
        self.put(label + ".http.json", canonical(info))
        target = saved if response.ok else self.root / (label + ".error.gz")
        self.put(target.name, gzip.compress(response.content, mtime=0))
        response.raise_for_status()
        return json.loads(response.content)

    def body(self, label):
        return json.loads(gzip.decompress(self.get(label + ".body.gz")))


def bind_file_transport(config, wire):
    """Include changes to multipart metadata in the identity of a paid request."""
    if config["vendor"] == "openai" and config["mode"] == "batch":
        from .providers.openai import audio_format

        suffix, mime = audio_format(wire)
        if suffix != "wav":
            return {
                **config,
                "upload": {"filename": "audio." + suffix, "content_type": mime},
            }
    return config


def capture(name, config, wire, store, epoch, env):
    """Epoch pins the comparison window when a provider exposes only a mutable alias."""
    from . import stream

    config = bind_file_transport(config, wire)
    module = provider(name)
    claim = {"wire_sha256": digest(wire), "recipe": config, "model_edition": epoch}
    directory = Path(store) / digest(canonical(claim))
    archive = Archive(directory)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (directory / "legacy-provenance.json").exists():
            if json.loads(archive.get("request.json")) != claim:
                raise ValueError("historical request claim mismatch")
            saved = json.loads(archive.get("transcript.json"))
            if (
                saved.get("wire_sha256") != claim["wire_sha256"]
                or saved.get("recipe_sha256") != digest(canonical(config))
                or not isinstance(saved.get("text"), str)
                or saved.get("status") != ("ok" if saved["text"].strip() else "empty")
            ):
                raise ValueError("historical receipt requires reconciliation")
            return saved
        if not (directory / "request.json").exists():
            archive.put("request.json", canonical(claim))
            commit = subprocess.run(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
            )
            archive.put(
                "provenance.json",
                canonical(
                    {
                        "started_utc": datetime.now(timezone.utc).isoformat(),
                        "checkout_commit": (
                            commit.stdout.strip() if commit.returncode == 0 else None
                        ),
                        "capture_sources_sha256": {
                            str(p.relative_to(ROOT)): digest(p.read_bytes())
                            for p in [
                                ROOT / "core.py",
                                ROOT / "stream.py",
                                ROOT / "providers" / (name + ".py"),
                            ]
                        },
                    }
                ),
            )
        if config["mode"] == "live":
            stream.run(module, config, wire, archive, env)
            text, reported = stream.extract(module, config, archive)
        else:
            module.run(config, wire, archive, env)
            text, reported = module.extract(config, archive)
        if not isinstance(text, str):
            raise ValueError("successful response missing transcript string")
        result = {
            "status": "ok" if text.strip() else "empty",
            "text": text,
            "reported": reported,
            "wire_sha256": claim["wire_sha256"],
            "recipe_sha256": digest(canonical(config)),
        }
        archive.put("transcript.json", canonical(result))
        return result


def model_identity(body, requested, field="model", revision="model_version"):
    actual = body.get(field)
    if actual is not None and actual != requested:
        raise ValueError(f"model mismatch: requested {requested}, returned {actual}")
    return {
        "model": actual,
        "version": body.get(revision),
        "evidence": "reported" if actual else "not reported",
    }


def text_field(body):
    value = body["text"]
    if not isinstance(value, str):
        raise ValueError("response missing transcript string")
    return value


def event_text(value):
    if not isinstance(value, str):
        raise ValueError("invalid transcript")
    return value
