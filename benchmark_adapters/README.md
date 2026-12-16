# Vendor capture and dictation recipes

[Run a comparison](../docs/run-your-own.md) · [Runner](run.py) · [Provider code](providers/) · [Request settings](recipes/)

## Provider setup

Copy [`.env.example`](../.env.example) to `.env` in the repository root. Use `--env-file .env` with the runner or the lower-level `capture` command. You can also export variables in your shell. Only the providers you select need credentials.

| Name for `--vendors` | Settings |
| --- | --- |
| `omi` | `OMI_API_KEY` and optionally `OMI_EVAL_HOST` for your region |
| `deepgram` | `DEEPGRAM_API_KEY` |
| `elevenlabs` | `ELEVENLABS_API_KEY` |
| `assemblyai` | `ASSEMBLYAI_API_KEY` |
| `openai` | `OPENAI_API_KEY` |
| `mistral` | `MISTRAL_API_KEY` |
| `reson8` | `RESON8_API_KEY` |
| `soniox` | `SONIOX_API_KEY` |
| `speechmatics` | `SPEECHMATICS_API_KEY` |
| `microsoft` | `AZURE_FOUNDRY_SPEECH_ENDPOINT` and `AZURE_FOUNDRY_API_KEY` for batch. Use both names with the `_2` suffix for live. |
| `google` | Google Application Default Credentials, `GOOGLE_EVAL_PROJECT`, optional `GOOGLE_EVAL_REGION` and a batch staging bucket in `GOOGLE_EVAL_BUCKET`. Install `google-cloud-speech` and `google-cloud-storage`. |
| `gemini` | Google Application Default Credentials and `VERTEX_EVAL_PROJECT`. Install `google-auth` and FFmpeg. Batch only. |

Use `--mode batch` for files or `--mode live` for paced streaming. The runner’s `--mode dictation` requests formatted batch output and `--mode live-dictation` requests formatted realtime output. Omi and Deepgram have native settings in both modes. In realtime, providers without a formatting option stop with an error. Capture them with `--mode live` instead. OpenAI and ElevenLabs use prompted recipes. ElevenLabs adds a billable editing step. Check the [recipes](recipes/) before comparing modes.

The [Omi recipe](recipes/omi.json) keeps the original request ID `omi-medical-1`. At the Medical 2 launch, this alias routed to `omi-medical-2` and the response could still echo the older ID. Check the model version when comparing a new run with a published score.

## Individual captures

The default is the provider's standard English request for the chosen model. Use the same code for a public dataset or your own local files. The capture sends audio to the provider you choose. Reference texts stay on your machine. Provider credentials come from environment variables; keep the receipt directory private because the returned bodies contain transcripts and may contain provider file URLs.

For Omi Medical realtime, set `OMI_API_KEY` and use `--vendor omi --mode live`. The adapter sends 20 ms microphone-paced PCM packets to the regional WebSocket and checks the served model at connection time. It scores one prediction per stream, the `final_transcript` from the closing `canonical_record` event. The receipt keeps both the confirmed turns and the closing transcript in `stream-outputs.json`, along with the server-reported source in the prediction metadata. Add `--dictation formatted` to receive the written note in the closing record. Live captions stay unchanged.

For Gemini 4 Neon batch, use `--vendor gemini --mode batch` with `VERTEX_EVAL_PROJECT`, Google application default credentials, `google-auth`, and FFmpeg. The adapter submits lossless FLAC to Google Vertex with the fixed transcription instruction in the recipe. It accepts a completed transcript only when Google confirms the requested model. The Microsoft recipes record the Azure ML registry URI alongside the model name Azure Speech accepts. Verify the batch catalog version and the realtime deployment version when starting a new edition.

From the repository root, install the scorer and adapters:

```sh
python3.12 -m pip install -r medical_scorer/requirements.txt -r benchmark_adapters/requirements.txt
python3.12 -m pip install -r medical_scorer/sources/requirements.txt
python3.12 medical_scorer/sources/audio.py fetch-set med-term-en ./audio --limit 2 > files.jsonl
python3.12 -m benchmark_adapters capture files.jsonl standard.jsonl --vendor deepgram --mode batch --edition study-1 --store ./local-receipts
python3.12 -m benchmark_adapters capture files.jsonl dictation.jsonl --vendor deepgram --mode batch --edition study-1 --store ./local-receipts --by-task
```

Export `DEEPGRAM_API_KEY` for this example. Local JSONL rows carry `dataset`, `id`, an `audio` path, and the WAV `wire_sha256` (or `sha256`). For `--by-task`, include `scenario` and `reference_form`. Relative paths resolve from the manifest. Use the same self-chosen edition across comparable calls. Use an immutable vendor release identifier when available. Start a new edition when comparing a newer floating model alias. Each JSON recipe lists source documentation, transport capabilities and condition overrides. The provider modules implement submission and extraction. The client fingerprints the actual resolved request including endpoint, model and live pacing. Different reference views can share that capture.

| Option | Behavior |
|---|---|
| No condition | Standard request on every file. Primary comparison. |
| `--by-task` | Use supported native handling for spoken commands on formatted-note tasks. Use standard speech recognition for ordinary clinical speech. |
| `--by-task --include-experimental` | Also test documented scenario/context prompts or a vendor's second-stage text editor when applicable. |
| `--dictation literal` or `--dictation formatted` | Explicitly test that condition for the selected model. The benchmark accepts `true` as a synonym for `formatted`. Unsupported explicit requests fail. |

Review the output reason and effective request digest. Literal with a baseline recipe describes the unchanged request, without a vendor guarantee about command retention. For Deepgram native formatted output, use the provider's `paragraphs.transcript` so paragraph breaks survive extraction. This includes automatic paragraphing. The default captures the ordinary flat transcript. For Scribe v3 batch a provider edit is a second, billable step. An editing failure leaves the original available in its receipt and fails the edited row. For Scribe v3 Live, use `--vendor elevenlabs --mode live` and set `ELEVENLABS_API_KEY`. The adapter uses the standalone speech endpoint with automatic voice activity detection and a final commit. For paced realtime install FFmpeg; Google requires `google-cloud-speech`, `google-cloud-storage` and ADC.

HTTP responses are written before interpretation. Use `python3.12 -m benchmark_adapters replay RECEIPT_DIRECTORY` to re-extract without a provider call. The receipt ID includes the audio bytes actually sent, the effective request and the edition. A provider-side revision, when available, is recorded in the result. Review missing or unexpected model identity before pooling editions. An interrupted, unacknowledged billable submission requires reconciliation. Store raw receipts outside Git.

To evaluate two prediction files on the same reference view:

```sh
python3.12 -m benchmark_adapters.compare references.jsonl standard.jsonl dictation.jsonl
```

The comparison reports coverage, word error rate, named-drug edits, missed doses and dropped negations. Formatted references also get an F1 for colons and line/paragraph breaks matched at the same adjacent words. This is a layout diagnostic. Punctuation can be right even where nearby recognition errors make the positional match fail. Consult the full medical scorer for the primary board, including vendor-blind reference corrections.

A shared, versioned text-only renderer is also available. Run `python3.12 -m benchmark_adapters.render files.jsonl standard.jsonl rendered.jsonl` on a task-labelled manifest. It retains the original prediction and renders common layout commands on formatted command-dictation rows. Report it as a separate post-processing condition. It does not implement every medical note convention.
