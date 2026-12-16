"""Chirp 3 Speech V2. ADC owns auth; the file API uses a generation-pinned scratch object."""

import base64
import gzip
import hashlib
import json
import time
import uuid

from ..core import canonical, event_text, model_identity


def settings(mode, env):
    from ..core import base_request

    return base_request("google", mode, env)


def resources(config, env):
    from google.api_core.client_options import ClientOptions
    from google.cloud.speech_v2 import SpeechClient
    from google.cloud.speech_v2.types import cloud_speech as stt

    client = SpeechClient(client_options=ClientOptions(api_endpoint=config["endpoint"]))
    recognizer = f"projects/{env['GOOGLE_EVAL_PROJECT']}/locations/{config['location']}/recognizers/_"
    return stt, client, recognizer


def run(config, wire, archive, env):
    from google.api_core import operation
    from google.api_core.exceptions import NotFound, PreconditionFailed
    from google.cloud import storage

    state_file = archive.root / "gcs.json"
    if (archive.root / "google-result.pb.gz").exists() and (
        archive.root / "cleaned"
    ).exists():
        return
    stt, client, recognizer = resources(config, env)
    storage_client = storage.Client(project=env["GOOGLE_EVAL_PROJECT"])
    if not state_file.exists():
        archive.put(
            "gcs.json",
            canonical(
                {
                    "bucket": env["GOOGLE_EVAL_BUCKET"],
                    "name": f"speech-eval/{uuid.uuid4().hex}.wav",
                }
            ),
        )
    state = json.loads(state_file.read_bytes())
    bucket = storage_client.bucket(state["bucket"])
    blob = bucket.blob(state["name"])
    if "generation" not in state:
        try:
            blob.upload_from_string(
                wire, content_type="audio/wav", if_generation_match=0
            )
        except PreconditionFailed:
            blob.reload()
        # Composite/external objects cannot be adopted without an exact content digest.
        if blob.md5_hash != base64.b64encode(hashlib.md5(wire).digest()).decode():
            raise ValueError("Google scratch object checksum mismatch")
        state["generation"] = int(blob.generation)
        archive.put("gcs.json", canonical(state))
    if not (archive.root / "google-result.pb.gz").exists():
        if "operation" in state:
            ops = client.transport.operations_client
            saved = ops.get_operation(state["operation"])
            future = operation.from_gapic(saved, ops, stt.BatchRecognizeResponse)
        else:
            if (archive.root / "google-submit.sent").exists():
                raise RuntimeError(
                    "Google job submission unconfirmed; reconcile operation before retry"
                )
            request = stt.BatchRecognizeRequest(
                recognizer=recognizer,
                config=stt.RecognitionConfig(
                    **config["parameters"], auto_decoding_config={}
                ),
                files=[{"uri": f"gs://{bucket.name}/{blob.name}"}],
                recognition_output_config={"inline_response_config": {}},
            )
            archive.put("google-submit.sent", b"1")
            future = client.batch_recognize(request=request, retry=None)
            state["operation"] = future.operation.name
            archive.put("gcs.json", canonical(state))
        result = future.result(timeout=3600)
        archive.put(
            "google-result.pb.gz",
            gzip.compress(type(result).pb(result).SerializeToString(), mtime=0),
        )
    # The response is durable before cleanup. A cleanup error can be retried independently of recognition.
    try:
        blob.delete(if_generation_match=state["generation"])
    except NotFound:
        pass
    archive.put("cleaned", b"1")


def extract(config, archive):
    from google.cloud.speech_v2.types import cloud_speech as stt

    state = json.loads(archive.get("gcs.json"))
    parsed = stt.BatchRecognizeResponse.deserialize(
        gzip.decompress(archive.get("google-result.pb.gz"))
    )
    uri = f"gs://{state['bucket']}/{state['name']}"
    if uri not in parsed.results:
        raise ValueError("Google operation omitted requested audio")
    result = parsed.results[uri]
    if (
        result.error.code
        or stt.BatchRecognizeFileResult.pb(result).WhichOneof("result")
        != "inline_result"
    ):
        raise ValueError("Google returned failed or missing inline file result")
    parts = []
    for segment in result.inline_result.transcript.results:
        if not segment.alternatives:
            raise ValueError(
                "Google returned recognition metadata without a transcript alternative"
            )
        parts.append(event_text(segment.alternatives[0].transcript))
    if not parts:
        raise ValueError("Google file result contained no transcript alternative")
    return " ".join(parts).strip(), model_identity({}, config["model"])


def streaming(config, wire, env, journal):
    stt, client, recognizer = resources(config, env)
    cfg = stt.RecognitionConfig(
        **config["parameters"],
        explicit_decoding_config={
            "encoding": stt.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
            "sample_rate_hertz": 16000,
            "audio_channel_count": 1,
        },
    )
    settings = stt.StreamingRecognitionConfig(
        config=cfg, streaming_features={"interim_results": True}
    )
    sent_total = 0
    for offset in range(0, len(wire), 240 * 32000):
        block = memoryview(wire)[offset : offset + 240 * 32000]
        sent = 0

        def messages():
            nonlocal sent
            yield stt.StreamingRecognizeRequest(
                recognizer=recognizer, streaming_config=settings
            )
            origin = time.monotonic()
            for pos in range(0, len(block), 3200):
                packet = bytes(block[pos : pos + 3200])
                time.sleep(
                    max(0, origin + (sent + len(packet)) / 32000 - time.monotonic())
                )
                sent += len(packet)
                yield stt.StreamingRecognizeRequest(audio=packet)

        journal.record({"transport": "google-segment-start", "offset_bytes": offset})
        for item in client.streaming_recognize(
            requests=messages(), retry=None, timeout=310
        ):
            # Retain the received proto before inspecting any transcript or alternatives.
            binary = type(item).pb(item).SerializeToString()
            journal.record(
                {
                    "transport": "google-protobuf",
                    "base64": base64.b64encode(binary).decode("ascii"),
                }
            )
        if sent != len(block):
            raise ValueError("Google stream closed before consuming submitted audio")
        sent_total += sent
        journal.record({"transport": "google-segment-end", "sent": sent})
    return sent_total


def stream_extract(config, rows):
    from google.cloud.speech_v2.types import cloud_speech as stt

    pending = False
    parts = []
    for row in rows:
        if row.get("transport") == "google-segment-end" and pending:
            raise ValueError("Google stream ended with an unfinalized partial")
        if row.get("transport") != "google-protobuf":
            continue
        message = stt.StreamingRecognizeResponse.deserialize(
            base64.b64decode(row["base64"], validate=True)
        )
        if getattr(message, "error", None) and message.error.code:
            raise ValueError("Google stream reported an error")
        for result in message.results:
            if not result.alternatives:
                raise ValueError("Google recognition result omitted its alternative")
            words = event_text(result.alternatives[0].transcript)
            pending = not result.is_final and bool(words)
            if result.is_final:
                parts.append(words)
    if not parts:
        raise ValueError("Google stream produced no final alternative")
    return " ".join(parts).strip(), model_identity({}, config["model"])
