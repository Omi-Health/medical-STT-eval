"""Paced streaming, a write-ahead provider event journal, and offline final extraction."""

import asyncio
import base64
import hashlib
import json
import os
import re
import subprocess
import time
from urllib.parse import urlencode

from .core import canonical, event_text, model_identity


def protocol(config):
    if config["mode"] != "live":
        return {"transport": "file", "encoding": "source"}
    vendor = config["vendor"]
    rate = 24000 if vendor == "openai" else 16000
    methods = {
        "assemblyai": "force_then_terminate",
        "deepgram": "close_stream",
        "elevenlabs": "vad_then_commit",
        "google": "grpc_eof",
        "microsoft": "commit",
        "mistral": "input_audio_end",
        "reson8": "flush_confirmation",
        "omi": "stop_then_canonical_record",
        "openai": "commit",
        "soniox": "empty_message",
        "speechmatics": "end_of_stream",
    }
    if vendor not in methods:
        raise ValueError(f"unqualified realtime transport: {vendor}")
    return {
        "transport": "grpc" if vendor == "google" else "websocket",
        "version": 1,
        "encoding": "pcm_s16le",
        "rate": rate,
        "channels": 1,
        "pacing": "after_packet_capture",
        "packet_ms": {"assemblyai": 50, "google": 100}.get(vendor, 20),
        "tail_ms": {"elevenlabs": 3000, "assemblyai": 600, "reson8": 3000}.get(vendor, 0),
        "segment_seconds": 240 if vendor == "google" else None,
        "end": methods[vendor],
    }


def prepare_wire(config, source):
    if config["mode"] != "live":
        if config["vendor"] == "gemini":
            return subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-i", "pipe:0", "-map",
                 "0:a:0", "-map_metadata", "-1", "-c:a", "flac", "-f", "flac", "pipe:1"],
                input=source, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True
            ).stdout
        return source
    transport = protocol(config)
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-i",
        "pipe:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(transport["rate"]),
        "-f",
        "s16le",
        "pipe:1",
    ]
    result = subprocess.run(
        args, input=source, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True
    )
    if not result.stdout:
        raise ValueError("decoding produced no audio")
    return result.stdout + bytes(transport["tail_ms"] * transport["rate"] * 2 // 1000)


class Journal:
    def __init__(self, archive, env):
        self.path = archive.root / "stream-events.jsonl"
        self.secrets = tuple(
            v
            for k, v in env.items()
            if isinstance(v, str)
            and len(v) >= 8
            and any(
                word in k.lower() for word in ("key", "token", "secret", "password")
            )
        )
        self.file = self.path.open("xb")

    def clean(self, value):
        if isinstance(value, dict):

            def credential_field(k):
                key = k.lower().replace("-", "_")
                return key in {
                    "authorization",
                    "api_key",
                    "token",
                    "bearer",
                    "secret",
                    "password",
                    "signature",
                    "signed_url",
                } or key.endswith(
                    (
                        "_api_key",
                        "_access_key",
                        "_token",
                        "_secret",
                        "_password",
                        "_signature",
                        "_signed_url",
                    )
                )

            return {
                k: ("[redacted]" if credential_field(k) else self.clean(v))
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [self.clean(item) for item in value]
        if isinstance(value, str):
            for secret in self.secrets:
                value = value.replace(secret, "[redacted]")
            value = re.sub(
                r'(?i)((?:https?|wss?)://[^\s?"<>]+)\?[^\s"<>]+',
                r"\1?[redacted]",
                value,
            )
        return value

    def record(self, entry):
        self.file.write(
            canonical({"time": time.monotonic(), "event": self.clean(entry)}) + b"\n"
        )
        self.file.flush()
        # fsync on final/failed capture close; append and flush each arriving event.

    def from_wire(self, frame):
        raw = (
            frame.decode("utf-8", errors="replace")
            if isinstance(frame, bytes)
            else frame
        )
        try:
            parsed = json.loads(raw)
        except ValueError:
            redacted = self.clean(raw)
            if re.search(
                r"(?i)authorization|api[-_]?key|password|secret|access[-_]?token|signature",
                redacted,
            ):
                redacted = "[malformed frame with credential fields withheld]"
            self.record(
                {
                    "transport": "malformed",
                    "raw": redacted,
                    "size": len(raw),
                    "sha256": hashlib.sha256(raw.encode()).hexdigest(),
                }
            )
            raise ValueError("provider sent malformed JSON")
        scrubbed = self.clean(parsed)
        if scrubbed == parsed:
            self.record({"transport": "received", "raw": raw})
        else:
            self.record({"transport": "received", "data": scrubbed, "redacted": True})
        if not isinstance(parsed, dict):
            raise ValueError("invalid provider event type")
        return parsed

    def close(self):
        os.fsync(self.file.fileno())
        self.file.close()


def wire_query(parameters):
    return urlencode(
        {k: str(v).lower() if isinstance(v, bool) else v for k, v in parameters.items()}
    )


def socket_config(module, cfg, env):
    vendor, params = cfg["vendor"], cfg["parameters"]
    url, headers, start, ready, end = cfg["endpoint"], {}, None, None, None
    if vendor in ("deepgram", "assemblyai"):
        url += "?" + wire_query(params)
        if vendor == "deepgram":
            headers = {"Authorization": "Token " + env["DEEPGRAM_API_KEY"]}
            end = {"type": "CloseStream"}
        else:
            headers = {"Authorization": env["ASSEMBLYAI_API_KEY"]}
            ready, end = "Begin", {"type": "Terminate"}
    elif vendor == "reson8":
        url += "?" + wire_query(params)
        headers = {"Authorization": "ApiKey " + env["RESON8_API_KEY"]}
        end = {"type": "flush_request", "id": "benchmark-finalize"}
    elif vendor == "mistral":
        url += "?" + wire_query({"model": cfg["model"]})
        headers = {"Authorization": "Bearer " + env["MISTRAL_API_KEY"]}
        start, ready = {"type": "session.update", **params}, "session.updated"
        end = {"type": "input_audio.end"}
    elif vendor == "omi":
        from uuid import uuid4

        start = {
            **params,
            "type": "start",
            "api_key": env["OMI_API_KEY"],
            "session_id": uuid4().hex,
        }
        ready, end = "ready", {"type": "stop"}
    elif vendor == "speechmatics":
        headers = {"Authorization": "Bearer " + env["SPEECHMATICS_API_KEY"]}
        start, ready = params, "RecognitionStarted"
    elif vendor == "soniox":
        start = {**params, "api_key": env["SONIOX_API_KEY"]}
    elif vendor in ("openai", "microsoft"):
        headers = (
            {"Authorization": "Bearer " + env["OPENAI_API_KEY"]}
            if vendor == "openai"
            else {"api-key": env["AZURE_FOUNDRY_API_KEY_2"]}
        )
        start, ready = {"type": "session.update", **params}, "session.updated"
        end = {"type": "input_audio_buffer.commit"}
    elif vendor == "elevenlabs":
        url += "?" + wire_query(params)
        headers, ready = module.auth(env), "session_started"
        end = {"message_type": "input_audio_chunk", "audio_base_64": "",
               "sample_rate": 16000, "commit": True}
    else:
        raise ValueError("unqualified realtime transport")
    return url, headers, start, ready, end


def event_kind(event):
    return event.get("type") or event.get("message_type") or event.get("message")


def validate_event(event):
    if str(event.get("message_type", "")).endswith("_error") or event_kind(event) in {
        "quota_exceeded", "rate_limited", "commit_throttled", "input_error",
        "error",
        "Error",
        "client_error",
        "conversation.item.input_audio_transcription.failed",
    } or event.get("error_code"):
        raise ValueError("provider reported a realtime error")


def terminal(vendor, event):
    kind = event_kind(event)
    if vendor == "reson8":
        return kind == "flush_confirmation" and event.get("id") == "benchmark-finalize"
    if vendor == "mistral":
        return kind == "transcription.done"
    return (
        {
            "deepgram": "Metadata",
            "assemblyai": "Termination",
            "speechmatics": "EndOfTranscript",
            "omi": "canonical_record",
        }.get(vendor)
        == kind
        if vendor in {"deepgram", "assemblyai", "speechmatics", "omi"}
        else vendor == "soniox" and event.get("finished") is True
    )


async def send_audio(ws, receiver, cfg, wire):
    vendor, transport = cfg["vendor"], protocol(cfg)
    stride = transport["rate"] * 2 * transport["packet_ms"] // 1000
    start = time.monotonic()
    sent = count = 0
    while sent < len(wire):
        if receiver.done():
            await receiver
            raise ValueError("provider closed before consuming all audio")
        remaining = len(wire) - sent
        size = (
            remaining if vendor == "assemblyai" and remaining < 2 * stride else stride
        )
        frame = wire[sent : sent + size]
        target = start + (sent + len(frame)) / (2 * transport["rate"])
        await asyncio.sleep(max(0, target - time.monotonic()))
        if vendor in {"openai", "microsoft", "elevenlabs", "mistral"}:
            audio = base64.b64encode(frame).decode("ascii")
            message = (
                {"message_type": "input_audio_chunk", "audio_base_64": audio,
                 "sample_rate": 16000, "commit": False}
                if vendor == "elevenlabs"
                else {"type": "input_audio.append" if vendor == "mistral" else "input_audio_buffer.append", "audio": audio}
            )
            await ws.send(json.dumps(message))
        else:
            await ws.send(frame)
        sent += len(frame)
        count += 1
    return sent, count


async def websocket(module, cfg, wire, journal, env):
    from websockets.asyncio.client import connect

    vendor = cfg["vendor"]
    url, headers, start, ready, end = socket_config(module, cfg, env)
    stop_sent = False
    async with connect(
        url,
        additional_headers=headers,
        open_timeout=25,
        close_timeout=3,
        max_size=8 << 20,
    ) as ws:
        if vendor == "mistral":
            created = journal.from_wire(await asyncio.wait_for(ws.recv(), 25))
            validate_event(created)
            if event_kind(created) != "session.created":
                raise ValueError("missing Mistral session creation")
        if start:
            await ws.send(json.dumps(start))
        if ready:
            async with asyncio.timeout(30):
                while True:
                    event = journal.from_wire(await ws.recv())
                    validate_event(event)
                    if event_kind(event) == ready:
                        if vendor == "mistral":
                            settings = event["session"]
                            if any(settings.get(k) != v for k, v in cfg["parameters"]["session"].items()):
                                raise ValueError("unexpected Mistral audio or language settings")
                        if (
                            vendor == "omi"
                            and event.get("model", {}).get("served") != cfg["model"]
                        ):
                            raise ValueError("unexpected Omi served model")
                        if vendor == "elevenlabs":
                            served = event.get("config", {}).get("model_id")
                            if served is not None and served != cfg["model"]:
                                raise ValueError("unexpected Scribe model")
                        break

        async def receive():
            async for frame in ws:
                event = journal.from_wire(frame)
                validate_event(event)
                kind = event_kind(event)
                if vendor == "elevenlabs" and kind == "committed_transcript" and stop_sent:
                    return
                if terminal(vendor, event) or (
                    stop_sent
                    and vendor in {"microsoft", "openai"}
                    and kind == "conversation.item.input_audio_transcription.completed"
                ):
                    if not stop_sent:
                        raise ValueError("provider terminated before stop")
                    return
            raise ValueError("stream closed without its terminal event")

        receiver = asyncio.create_task(receive())
        try:
            sent, count = await send_audio(ws, receiver, cfg, wire)
            stop_sent = True
            journal.record({"transport": "sent-all", "sent": sent, "packets": count})
            if vendor == "assemblyai":
                await ws.send(json.dumps({"type": "ForceEndpoint"}))
                await asyncio.sleep(1)
            if vendor == "speechmatics":
                end = {"message": "EndOfStream", "last_seq_no": count}
            await ws.send("" if vendor == "soniox" else json.dumps(end))
            await asyncio.wait_for(receiver, timeout=30 if vendor == "elevenlabs" else 120)
        finally:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
    return sent


def run(module, config, wire, archive, env):
    expected = protocol(config)
    if config.get("transport", expected) != expected or not wire or len(wire) % 2:
        raise ValueError("invalid streamed audio or transport recipe")
    if (archive.root / "stream-complete.json").exists():
        return
    if (archive.root / "stream-started").exists():
        raise RuntimeError(
            "partial streaming capture exists; reconcile before a paid retry"
        )
    archive.put("stream-started", b"1")
    journal = Journal(archive, env)
    try:
        if config["vendor"] == "google":
            sent = module.streaming(config, wire, env, journal)
        else:
            sent = asyncio.run(websocket(module, config, wire, journal, env))
        if sent != len(wire):
            raise ValueError("partial wire submission")
    finally:
        journal.close()
    archive.put(
        "stream-complete.json",
        canonical(
            {"sent_bytes": len(wire), "sent_sha256": hashlib.sha256(wire).hexdigest()}
        ),
    )


def events(archive):
    with (archive.root / "stream-events.jsonl").open() as records:
        for record in records:
            row = json.loads(record)["event"]
            if row.get("transport") == "received" and "raw" in row:
                row["data"] = json.loads(row["raw"])
            yield row


def extract(module, cfg, archive):
    if not (archive.root / "stream-complete.json").exists():
        raise ValueError("cannot score an unfinished stream")
    vendor = cfg["vendor"]
    if vendor == "omi":
        texts, identity = module.streaming_outputs(cfg, events(archive))
        archive.put("stream-outputs.json", canonical(texts))
        return texts["closing_record"], identity
    if vendor == "google":
        return module.stream_extract(cfg, events(archive))
    parts, pending, committed, sessions, ids = {}, set(), [], [], []
    assembly_begin = metadata = None
    final_count = 0
    scribe_started = scribe_sent = scribe_committed = False
    done = False
    for idx, row in enumerate(events(archive)):
        if vendor == "elevenlabs" and row.get("transport") == "sent-all":
            scribe_sent = True
        if row.get("transport") != "received":
            continue
        data = row["data"]
        validate_event(data)
        kind = event_kind(data)
        done |= terminal(vendor, data)
        if vendor == "mistral":
            if kind in {"session.created", "session.updated"}:
                model = data.get("session", {}).get("model")
                if model:
                    ids.append(model)
            if kind == "transcription.done":
                parts[0] = event_text(data["text"])
                if data.get("model"):
                    ids.append(data["model"])
        elif vendor == "reson8":
            if kind == "transcript" and data.get("is_final") is True:
                parts[len(parts)] = event_text(data["text"])
        elif vendor == "deepgram":
            if kind == "Results" and data["is_final"]:
                parts[(data["start"], data["duration"])] = event_text(
                    data["channel"]["alternatives"][0]["transcript"]
                )
                final_count += 1
            if kind == "Metadata":
                metadata = data
        elif vendor == "soniox":
            if data.get("model"):
                ids.append(data["model"])
            for token in data.get("tokens", []):
                value = event_text(token["text"])
                if token["is_final"] and value not in {"<end>", "<fin>"}:
                    parts[len(parts)] = value
        elif vendor == "assemblyai":
            if kind == "Begin":
                assembly_begin = data.get("configuration")
            elif kind == "Turn":
                order, value = data["turn_order"], event_text(data["transcript"])
                if data["end_of_turn"]:
                    parts[order] = value
                    pending.discard(order)
                elif value:
                    pending.add(order)
        elif vendor == "speechmatics":
            if kind == "RecognitionStarted" and "transcription_config" in data:
                reported = data["transcription_config"]
                if any(
                    reported[k] != cfg["parameters"]["transcription_config"][k]
                    for k in ("domain", "operating_point")
                    if k in reported
                ):
                    raise ValueError("Speechmatics recognition configuration mismatch")
                sessions.append(reported)
            if kind == "AddTranscript":
                item = data["metadata"]
                parts[item["start_time"]] = event_text(item["transcript"])
        elif vendor in {"microsoft", "openai"}:
            if kind == "session.updated":
                model = (
                    data.get("session", {})
                    .get("audio", {})
                    .get("input", {})
                    .get("transcription", {})
                    .get("model")
                )
                if model:
                    ids.append(model)
            elif kind == "input_audio_buffer.committed":
                committed.append(data["item_id"])
            elif kind == "conversation.item.input_audio_transcription.completed":
                parts[data["item_id"]] = event_text(data["transcript"])
        elif vendor == "elevenlabs":
            if kind == "session_started":
                if scribe_started:
                    raise ValueError("duplicate Scribe session")
                scribe_started = True
                served = data.get("config", {}).get("model_id")
                if served is not None:
                    ids.append(served)
            elif kind == "committed_transcript":
                if not scribe_started:
                    raise ValueError("missing Scribe session start")
                segment = data.get("segment_index")
                key = ("event", idx) if segment is None else ("segment", segment)
                text = event_text(data["text"]).strip()
                if key in parts and parts[key] != text:
                    raise ValueError("conflicting Scribe segment")
                parts[key] = text
                if scribe_sent:
                    scribe_committed = True
    if vendor in {"microsoft", "openai"}:
        if (
            not committed
            or len(set(committed)) != len(committed)
            or set(committed) != set(parts)
        ):
            raise ValueError("missing or mismatched commit acknowledgement")
        words = [parts[k] for k in committed]
    elif vendor == "elevenlabs":
        if not scribe_committed:
            raise ValueError("missing final Scribe commit after audio")
        words = list(parts.values())
    else:
        if not done or pending:
            raise ValueError("provider termination or pending final unconfirmed")
        words = [parts[k] for k in sorted(parts)]
    expected_model = cfg.get("expected_served_model", cfg["model"])
    if vendor == "mistral" and not ids:
        raise ValueError("Mistral did not confirm its served model")
    if any(model != expected_model for model in ids):
        raise ValueError(f"{vendor} reported a different recognition model")
    if vendor == "deepgram":
        if not final_count:
            raise ValueError("Deepgram returned no final transcript event")
        identity = module.identity(metadata or {})
    elif vendor == "assemblyai":
        if (
            not assembly_begin
            or assembly_begin.get("model") != cfg["model"]
            or assembly_begin.get("domain") != "medical-v1"
        ):
            raise ValueError("AssemblyAI medical model or domain not confirmed")
        identity = {
            "model": cfg["model"],
            "domain": "medical-v1",
            "evidence": "reported",
        }
    else:
        identity = model_identity({"model": ids[0]} if ids else {}, expected_model)
        if sessions:
            identity["configuration"] = sessions[0]
    return ("" if vendor == "soniox" else " ").join(
        w for w in words if w
    ).strip(), identity
