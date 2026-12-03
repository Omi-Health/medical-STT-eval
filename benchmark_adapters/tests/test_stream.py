import asyncio
import gzip
import hashlib
import io
import json
import shutil
import tempfile
import unittest
import wave
from unittest.mock import patch

from benchmark_adapters import core, stream
from benchmark_adapters.providers import (
    deepgram,
    elevenlabs,
    google,
    omi,
    openai,
    soniox,
)


def wav():
    data = io.BytesIO()
    with wave.open(data, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(b"\x01\x00" * 640)
    return data.getvalue()


class FakeSocket:
    def __init__(self, fail=False):
        self.queue = asyncio.Queue()
        self.audio = []
        self.fail = fail

    async def send(self, data):
        if isinstance(data, bytes):
            self.audio.append(data)
            return
        if json.loads(data).get("type") == "CloseStream":
            await self.queue.put(
                json.dumps(
                    {
                        "type": "Results",
                        "is_final": True,
                        "start": 0,
                        "duration": 0.04,
                        "channel": {"alternatives": [{"transcript": "five"}]},
                    }
                )
            )
            if not self.fail:
                await self.queue.put(
                    json.dumps(
                        {"type": "Metadata", "model_info": {"name": "medical-nova-3"}}
                    )
                )
            await self.queue.put(None)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self.queue.get()
        if item is None:
            raise StopAsyncIteration
        return item


class TestTransport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.arc = core.Archive(self.tmp.name)

    def complete(self, data):
        j = stream.Journal(self.arc, {})
        for event in data:
            j.from_wire(json.dumps(event))
        j.close()
        self.arc.put("stream-complete.json", b"{}")

    def test_exact_wire_paced_and_cached(self):
        cfg = deepgram.settings("live", {})
        audio = b"\x01\x00" * 640
        sock = FakeSocket()
        with patch("websockets.asyncio.client.connect", return_value=sock) as connect:
            for _ in range(2):
                stream.run(
                    deepgram,
                    cfg,
                    audio,
                    self.arc,
                    {"DEEPGRAM_API_KEY": "paid-test-placeholder"},
                )
            self.assertEqual(connect.call_count, 1)
            self.assertEqual(b"".join(sock.audio), audio)
        self.assertEqual(
            json.loads(self.arc.get("stream-complete.json"))["sent_sha256"],
            hashlib.sha256(audio).hexdigest(),
        )
        self.assertEqual(stream.extract(deepgram, cfg, self.arc)[0], "five")

    def test_omi_live_and_after_stop_outputs_are_distinct(self):
        cfg = core.recipe("omi", "live", None, {})
        self.complete(
            [
                {"type": "ready", "model": {"served": "omi-medical-1"}},
                {"type": "partial", "text": "extra draft"},
                {"type": "turn_final", "turn_id": "a", "text": "five"},
                {"type": "turn_final", "turn_id": "a", "text": "five"},
                {
                    "type": "canonical_record",
                    "final_transcript": "fifty",
                    "record": {"status": "complete", "source": "batch_record"},
                },
            ]
        )
        live, meta = stream.extract(omi, cfg, self.arc)
        self.assertEqual(live, "five")
        self.assertEqual(meta["closing_record_source"], "batch_record")
        self.assertEqual(
            json.loads(self.arc.get("stream-outputs.json"))["closing_record"], "fifty"
        )

    def test_omi_missing_model_record_or_changed_immutable_turn_is_an_error(self):
        cfg = omi.settings("live", {})
        ready = {"type": "ready", "model": {"served": cfg["model"]}}
        record = {
            "type": "canonical_record",
            "final_transcript": "",
            "record": {"status": "empty"},
        }
        turn = {"type": "turn_final", "turn_id": "a", "text": "one"}
        for items in (
            [record],
            [ready],
            [ready, turn, {**turn, "text": "two"}, record],
        ):
            with self.subTest(items=items), self.assertRaises(ValueError):
                omi.streaming_outputs(
                    cfg, ({"transport": "received", "data": x} for x in items)
                )

    def test_early_socket_close_preserves_event_and_stops_repurchase(self):
        cfg = deepgram.settings("live", {})
        sock = FakeSocket(fail=True)
        with patch("websockets.asyncio.client.connect", return_value=sock) as connect:
            with self.assertRaisesRegex(ValueError, "terminal"):
                stream.run(
                    deepgram,
                    cfg,
                    bytes(640),
                    self.arc,
                    {"DEEPGRAM_API_KEY": "paid-test-placeholder"},
                )
            self.assertIn(b"five", self.arc.get("stream-events.jsonl"))
            with self.assertRaisesRegex(ValueError, "unfinished"):
                stream.extract(deepgram, cfg, self.arc)
            with self.assertRaisesRegex(RuntimeError, "reconcile"):
                stream.run(
                    deepgram,
                    cfg,
                    bytes(640),
                    self.arc,
                    {"DEEPGRAM_API_KEY": "paid-test-placeholder"},
                )
            self.assertEqual(connect.call_count, 1)

    def test_journal_scrubs_secrets(self):
        credential = "THIS-CANNOT-LEAK"
        j = stream.Journal(self.arc, {"MOCK_API_KEY": credential})
        j.from_wire(
            json.dumps(
                {
                    "api_key": credential,
                    "nested": [{"signed_url": "wss://test/?tag=SECRET"}],
                    "details": "wss://server.test/?token=ABC",
                    "other": credential,
                }
            )
        )
        j.close()
        data = self.arc.get("stream-events.jsonl")
        for secret in (credential, "SECRET", "token=ABC"):
            self.assertNotIn(secret.encode(), data)

    def test_soniox_lexical_tokens_survive_scrubbing(self):
        self.complete(
            [
                {
                    "tokens": [
                        {"text": "no", "is_final": True},
                        {"text": " pain", "is_final": True},
                    ]
                },
                {"finished": True},
            ]
        )
        self.assertEqual(
            stream.extract(soniox, soniox.settings("live", {}), self.arc)[0], "no pain"
        )

    def test_mismatched_model_is_an_error(self):
        self.complete(
            [
                {
                    "type": "session.updated",
                    "session": {
                        "audio": {"input": {"transcription": {"model": "another"}}}
                    },
                },
                {"type": "input_audio_buffer.committed", "item_id": "1"},
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "1",
                    "transcript": "okay",
                },
            ]
        )
        with self.assertRaisesRegex(ValueError, "different recognition model"):
            stream.extract(openai, openai.settings("live", {}), self.arc)

    def test_empty_requires_commit_for_openai(self):
        self.complete(
            [
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "1",
                    "transcript": "",
                }
            ]
        )
        with self.assertRaisesRegex(ValueError, "commit acknowledgement"):
            stream.extract(openai, openai.settings("live", {}), self.arc)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_prepared_wire_contains_silence_and_matches_model_rate(self):
        recorded = wav()
        base = stream.prepare_wire({"mode": "live", "vendor": "soniox"}, recorded)
        for vendor, tail in [("assemblyai", 600), ("elevenlabs", 10000)]:
            cfg = {"mode": "live", "vendor": vendor}
            self.assertEqual(
                stream.prepare_wire(cfg, recorded), base + bytes(32 * tail)
            )
        self.assertEqual(
            stream.prepare_wire({"mode": "batch", "vendor": "google"}, recorded),
            recorded,
        )
        self.assertEqual(
            len(stream.prepare_wire({"mode": "live", "vendor": "openai"}, recorded)),
            1920,
        )

    def test_eleven_agent_missed_turn_cannot_be_a_partial_success(self):
        self.complete(
            [
                {
                    "type": "user_transcript",
                    "user_transcription_event": {
                        "event_id": 1,
                        "user_transcript": "five",
                    },
                }
            ]
        )
        cfg = elevenlabs.settings("live", {"ELEVEN_MEDICAL_BENCH_AGENT": "fixture"})
        self.arc.put(
            "agent-completed.json",
            json.dumps(
                {"status": "done", "model": cfg["model"], "user_turns": ["five", "ten"]}
            ).encode(),
        )
        with self.assertRaisesRegex(ValueError, "differs from observed"):
            stream.extract(elevenlabs, cfg, self.arc)

    def test_scribe_edit_never_substitutes_original(self):
        cfg = elevenlabs.settings("batch", {})
        cfg["parameters"]["transcript_edit"] = "format commands"
        data = {"text": "colon", "edited_transcript": {"kind": "error"}}
        self.arc.put("result.body.gz", gzip.compress(json.dumps(data).encode()))
        with self.assertRaisesRegex(ValueError, "completed edit"):
            elevenlabs.extract(cfg, self.arc)
        data["edited_transcript"] = {"kind": "transcript", "text": ":"}
        self.arc.put("result.body.gz", gzip.compress(json.dumps(data).encode()))
        self.assertEqual(elevenlabs.extract(cfg, self.arc)[0], ":")

    def test_google_missing_alternative_never_becomes_empty(self):
        try:
            from google.cloud.speech_v2.types import cloud_speech as stt
        except ImportError:
            self.skipTest("Google Speech V2 SDK required")
        uri = "gs://fixtures/a.wav"
        self.arc.put("gcs.json", b'{"bucket":"fixtures","name":"a.wav"}')
        for segment, text in [
            ({"language_code": "en-US"}, None),
            ({"alternatives": [{"transcript": "hello"}]}, "hello"),
        ]:
            response = stt.BatchRecognizeResponse(
                results={uri: {"inline_result": {"transcript": {"results": [segment]}}}}
            )
            self.arc.put(
                "google-result.pb.gz",
                gzip.compress(type(response).pb(response).SerializeToString()),
            )
            if text is None:
                with self.assertRaisesRegex(ValueError, "metadata"):
                    google.extract(google.settings("batch", {}), self.arc)
            else:
                self.assertEqual(
                    google.extract(google.settings("batch", {}), self.arc)[0], text
                )


if __name__ == "__main__":
    unittest.main()
