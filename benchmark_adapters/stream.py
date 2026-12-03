"""Paced streaming, a write-ahead provider event journal, and offline final extraction."""

import asyncio
import base64
import hashlib
import json
import os
import re
import subprocess
import time
from urllib.parse import urlencode, urlsplit

from .core import canonical, event_text, model_identity


def protocol(config):
    if config["mode"] != "live":
        return {"transport": "file", "encoding": "source"}
    vendor = config["vendor"]
    rate = 24000 if vendor == "openai" else 16000
    methods = {
        "assemblyai": "force_then_terminate",
        "deepgram": "close_stream",
        "elevenlabs": "agent_auto",
        "google": "grpc_eof",
        "microsoft": "commit",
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
        "tail_ms": {"elevenlabs": 10000, "assemblyai": 600}.get(vendor, 0),
        "segment_seconds": 240 if vendor == "google" else None,
        "end": methods[vendor],
    }


def prepare_wire(config, source):
    if config["mode"] != "live":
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
    import requests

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
        auth = module.auth(env)
        agent = requests.get(
            "https://api.elevenlabs.io/v1/convai/agents/" + params["agent_id"],
            headers=auth,
            timeout=25,
        )
        agent.raise_for_status()
        asr = agent.json()["conversation_config"]["asr"]
        if asr.get("provider") != cfg["model"] or asr.get("keywords"):
            raise ValueError("agent ASR model or keywords differ from the benchmark")
        response = requests.get(url, params=params, headers=auth, timeout=25)
        response.raise_for_status()
        url = response.json()["signed_url"]
        dest = urlsplit(url)
        if dest.scheme != "wss" or not (dest.hostname or "").endswith(".elevenlabs.io"):
            raise ValueError("invalid provider websocket")
        start, ready = {
            "type": "conversation_initiation_client_data"
        }, "conversation_initiation_metadata"
    else:
        raise ValueError("unqualified realtime transport")
    return url, headers, start, ready, end


def event_kind(event):
    return event.get("type") or event.get("message")


def validate_event(event):
    if event_kind(event) in {
        "error",
        "Error",
        "client_error",
        "conversation.item.input_audio_transcription.failed",
    } or event.get("error_code"):
        raise ValueError("provider reported a realtime error")


def terminal(vendor, event):
    kind = event_kind(event)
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
        if vendor in {"openai", "microsoft", "elevenlabs"}:
            audio = base64.b64encode(frame).decode("ascii")
            message = (
                {"user_audio_chunk": audio}
                if vendor == "elevenlabs"
                else {"type": "input_audio_buffer.append", "audio": audio}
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
    conversation = None
    stop_sent = False
    async with connect(
        url,
        additional_headers=headers,
        open_timeout=25,
        close_timeout=3,
        max_size=8 << 20,
    ) as ws:
        if start:
            await ws.send(json.dumps(start))
        if ready:
            async with asyncio.timeout(30):
                while True:
                    event = journal.from_wire(await ws.recv())
                    validate_event(event)
                    if event_kind(event) == ready:
                        if (
                            vendor == "omi"
                            and event.get("model", {}).get("served") != cfg["model"]
                        ):
                            raise ValueError("unexpected Omi served model")
                        if vendor == "elevenlabs":
                            conversation = event[
                                "conversation_initiation_metadata_event"
                            ]["conversation_id"]
                        break

        async def receive():
            async for frame in ws:
                event = journal.from_wire(frame)
                validate_event(event)
                kind = event_kind(event)
                if vendor == "elevenlabs" and kind == "ping":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "pong",
                                "event_id": event["ping_event"]["event_id"],
                            }
                        )
                    )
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
            if vendor == "elevenlabs":
                await asyncio.sleep(2)
                if receiver.done():
                    await receiver
            else:
                await ws.send("" if vendor == "soniox" else json.dumps(end))
                await asyncio.wait_for(receiver, timeout=120)
        finally:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
    return sent, conversation


def finish_agent(module, cfg, archive, env, conversation):
    import requests

    url = "https://api.elevenlabs.io/v1/convai/conversations/" + conversation
    until = time.monotonic() + 90
    while True:
        response = requests.get(url, headers=module.auth(env), timeout=20)
        response.raise_for_status()
        body = response.json()
        status = body.get("status")
        if status == "done":
            model = (
                body.get("metadata", {}).get("charging", {}).get("asr_usage", {}) or {}
            ).get("asr_model")
            turns = [
                t.get("message")
                for t in body.get("transcript", [])
                if t.get("role") == "user"
            ]
            archive.put(
                "agent-completed.json",
                canonical({"status": status, "model": model, "user_turns": turns}),
            )
            return
        if status == "failed" or time.monotonic() >= until:
            raise RuntimeError(
                "ElevenAgents conversation not confirmed finished; reconcile by conversation ID"
            )
        time.sleep(2)


def run(module, config, wire, archive, env):
    expected = protocol(config)
    if config.get("transport", expected) != expected or not wire or len(wire) % 2:
        raise ValueError("invalid streamed audio or transport recipe")
    if (archive.root / "stream-complete.json").exists():
        return
    delivered = archive.root / "agent-delivered.json"
    if delivered.exists():
        info = json.loads(delivered.read_bytes())
        finish_agent(module, config, archive, env, info["conversation"])
    else:
        if (archive.root / "stream-started").exists():
            raise RuntimeError(
                "partial streaming capture exists; reconcile before a paid retry"
            )
        archive.put("stream-started", b"1")
        journal = Journal(archive, env)
        try:
            if config["vendor"] == "google":
                sent = module.streaming(config, wire, env, journal)
                conversation = None
            else:
                sent, conversation = asyncio.run(
                    websocket(module, config, wire, journal, env)
                )
            if sent != len(wire):
                raise ValueError("partial wire submission")
        finally:
            journal.close()
        if config["vendor"] == "elevenlabs":
            if not conversation:
                raise ValueError("ElevenAgents conversation ID missing")
            archive.put(
                "agent-delivered.json", canonical({"conversation": conversation})
            )
            finish_agent(module, config, archive, env, conversation)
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
        return texts["confirmed_turns"], identity
    if vendor == "google":
        return module.stream_extract(cfg, events(archive))
    parts, pending, committed, sessions, ids = {}, set(), [], [], []
    assembly_begin = metadata = None
    final_count = 0
    last_tentative = last_agent_final = -1
    done = False
    for idx, row in enumerate(events(archive)):
        if row.get("transport") != "received":
            continue
        data = row["data"]
        validate_event(data)
        kind = event_kind(data)
        done |= terminal(vendor, data)
        if vendor == "deepgram":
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
            if kind == "tentative_user_transcript":
                last_tentative = idx
            if kind == "user_transcript":
                event = data["user_transcription_event"]
                index = event.get("event_id")
                key = ("position", idx) if index is None else ("id", index)
                value = event_text(event["user_transcript"]).strip()
                parts[key] = "" if value == "..." else value
                if value and value != "...":
                    last_agent_final = idx
    if vendor in {"microsoft", "openai"}:
        if (
            not committed
            or len(set(committed)) != len(committed)
            or set(committed) != set(parts)
        ):
            raise ValueError("missing or mismatched commit acknowledgement")
        words = [parts[k] for k in committed]
    elif vendor == "elevenlabs":
        result = json.loads(archive.get("agent-completed.json"))
        if result["model"] != cfg["model"] or result["status"] != "done":
            raise ValueError(
                "ElevenAgents did not confirm the requested ASR model and completion"
            )
        if not parts or last_tentative > last_agent_final:
            raise ValueError(
                "ElevenAgents yielded no committed transcript or left a tentative result"
            )
        words = list(parts.values())
        # Some sessions include an inactivity marker; never score it as speech.
        saved_turns = result.get("user_turns", [])
        if saved_turns:
            saved = " ".join(
                " ".join(t.split())
                for t in saved_turns
                if isinstance(t, str) and t.strip() != "..."
            )
            observed = " ".join(" ".join(t.split()) for t in words if t)
            if saved.strip() != observed.strip():
                raise ValueError(
                    "ElevenAgents saved conversation differs from observed committed user speech"
                )
        ids.append(result["model"])
    else:
        if not done or pending:
            raise ValueError("provider termination or pending final unconfirmed")
        words = [parts[k] for k in sorted(parts)]
    if any(model != cfg["model"] for model in ids):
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
        identity = model_identity({"model": ids[0]} if ids else {}, cfg["model"])
        if sessions:
            identity["configuration"] = sessions[0]
    return ("" if vendor == "soniox" else " ").join(
        w for w in words if w
    ).strip(), identity
