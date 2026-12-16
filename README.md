# Open Medical ASR Benchmark

“Five milligrams” and “fifty milligrams” differ by just one word. We score doses and drug names separately so you can see the mistakes that overall word error rates hide.

[Batch](#batch) · [Realtime](#realtime) · [Dictation](#dictation) · [By dataset](#results-by-dataset) · [Run your own benchmark](#run-your-own-benchmark)

<a id="leaderboard"></a>

## Batch

8,699 English recordings from PriMock57, Fareez OSCE, Eka and MultiMed. All three tables rank models by **word error rate (WER)**. M-WER counts errors on medical terms. Lower is better.

<!-- results -->

| Rank | Model | WER | M-WER | Drug errors | Dose errors | Returned |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Omi Medical 2 | 🥇 7.167% | 🥇 3.45% | 🥇 10.21% | 🥇 1.05% | 8,694/8,699 |
| 2 | AssemblyAI 3.7 | 🥈 7.917% | 4.11% | 24.27% | 5.09% | 8,699/8,699 |
| 3 | Reson8 Rumble-2 | 🥉 7.925% | 4.21% | 22.95% | 6.54% | 8,699/8,699 |
| 4 | ElevenLabs Scribe v3 | 8.170% | 🥉 3.69% | 🥈 12.23% | 🥉 2.67% | 8,699/8,699 |
| 5 | Microsoft MAI-2.5 | 8.262% | 🥈 3.66% | 14.56% | 3.72% | 8,699/8,699 |
| 6 | Speechmatics Enhanced Medical | 8.379% | 4.02% | 12.64% | 10.02% | 8,699/8,699 |
| 7 | OpenAI GPT Transcribe | 8.728% | 3.97% | 15.47% | 3.47% | 8,699/8,699 |
| 8 | Deepgram Nova-3 Medical | 8.732% | 4.02% | 🥉 12.34% | 6.95% | 8,699/8,699 |
| 9 | Soniox v6 | 8.850% | 4.40% | 19.82% | 6.95% | 8,699/8,699 |
| 10 | Voxtral Small Transcribe 3 | 9.191% | 4.37% | 15.17% | 13.17% | 8,699/8,699 |
| 11 | Google Chirp 3 | 9.382% | 4.51% | 13.45% | 🥈 1.94% | 8,683/8,699 |

<!-- /results -->

## Realtime

The same four datasets, scored on the final transcript after streaming.

<!-- results -->

| Rank | Model | WER | M-WER | Drug errors | Dose errors | Returned |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Omi Medical 2 | 🥇 7.37% | 🥇 3.64% | 🥇 10.31% | 🥇 1.05% | 8,699/8,699 |
| 2 | Reson8 Rumble-2 | 🥈 7.99% | 4.29% | 24.97% | 5.90% | 8,699/8,699 |
| 3 | AssemblyAI 3.7 | 🥉 8.14% | 4.26% | 24.87% | 4.12% | 8,699/8,699 |
| 4 | Microsoft MAI-2 Streaming | 8.21% | 🥈 3.81% | 14.66% | 5.49% | 8,699/8,699 |
| 5 | Speechmatics Enhanced Medical | 8.46% | 🥉 3.97% | 🥈 12.64% | 11.79% | 8,699/8,699 |
| 6 | Soniox v6 | 9.53% | 4.96% | 16.58% | 12.28% | 8,699/8,699 |
| 7 | Deepgram Nova-3 Medical | 9.64% | 4.72% | 🥉 13.65% | 6.95% | 8,699/8,699 |
| 8 | Google Chirp 3 | 9.68% | 5.15% | 19.01% | 🥈 2.02% | 8,699/8,699 |
| 9 | ElevenLabs Scribe v3 Live | 9.77% | 5.24% | 18.81% | 4.60% | 8,694/8,699 |
| 10 | OpenAI GPT Transcribe | 10.96% | 9.96% | 16.48% | 🥉 4.04% | 8,699/8,699 |
| 11 | Voxtral Mini Realtime 3 | 11.48% | 6.33% | 16.78% | 12.28% | 8,684/8,699 |

<!-- /results -->

## Dictation

We scored 224 formatted batch transcripts against the written notes. See the separate realtime results for [MED-Term](docs/results/README.md#med-term-realtime) and [Med-Dictate](docs/results/README.md#med-dictate-realtime).

<!-- results -->

| Rank | Model | WER | M-WER | Drug errors | Dose errors | Returned |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Omi Medical 2 | 🥇 3.59% | 🥈 1.38% | 🥉 4.65% | 🥉 4.17% | 224/224 |
| 2 | Deepgram Nova-3 Medical | 🥈 6.19% | 🥇 1.29% | 🥈 2.33% | 12.50% | 224/224 |
| 3 | ElevenLabs Scribe v3 | 🥉 10.13% | 7.21% | 🥇 0.00% | 🥇 0.00% | 220/224 |
| 4 | OpenAI GPT Transcribe | 14.81% | 🥉 3.04% | 9.30% | 🥇 0.00% | 224/224 |

<!-- /results -->

We add up errors across datasets and divide by the corresponding total number of medical terms, words, drug names or doses. [Scoring and coverage](docs/results/README.md#scoring) · [Download counts](docs/results/scores.csv)

Omi’s training data includes recordings from some of these public datasets, and other providers may have trained on them too. Our [website benchmark](https://omi.health/benchmark) uses a separate private evaluation set with no training overlap.

## Results by dataset

| Dataset on Hugging Face | Speech | Results |
| --- | --- | --- |
| [PriMock57](https://huggingface.co/datasets/omi-health/primock57) | Simulated primary care visits | [Batch](docs/results/README.md#primock57-batch) · [Realtime](docs/results/README.md#primock57-realtime) |
| [Fareez OSCE](https://huggingface.co/datasets/omi-health/fareez-osce) | Simulated clinical interviews | [Batch](docs/results/README.md#fareez-osce-batch) · [Realtime](docs/results/README.md#fareez-osce-realtime) |
| [Eka](https://huggingface.co/datasets/ekacare/eka-medical-asr-evaluation-dataset) | Dialogue, sentences and individual terms | [Batch](docs/results/README.md#eka-batch) · [Realtime](docs/results/README.md#eka-realtime) |
| [MultiMed](https://huggingface.co/datasets/leduckhai/MultiMed) | Captioned medical videos in English | [Batch](docs/results/README.md#multimed-batch) · [Realtime](docs/results/README.md#multimed-realtime) |
| [MED-Term](https://huggingface.co/datasets/corti/med-term) | Dictated medical terminology | [Formatted](docs/results/README.md#med-term-formatted-dictation) · [Realtime](docs/results/README.md#med-term-realtime) |
| [Med-Dictate](https://huggingface.co/datasets/corti/med-dictate) | Dictated notes with spoken commands | [Formatted](docs/results/README.md#med-dictate-formatted-dictation) · [Realtime](docs/results/README.md#med-dictate-realtime) |

## Run your own benchmark

### Check our results

Every table above uses public datasets, the provider settings in this repository and a local scorer. [Rerun any dataset](docs/run-your-own.md#public-datasets) with the providers you choose.

### Test your own recordings

1. **Prepare your dataset.** For each recording, include a transcript of what was actually said.
2. **Find the medical terms.** The scorer does this automatically. If you want a second check, an LLM can flag drug names and doses the scorer may have missed.
3. **Transcribe the audio.** Add your API keys to `.env` and use our adapters to run the same audio through each model. [Omi Medical 2 includes 25 free audio hours a month](https://omi.health/pricing).
4. **Compare the results.** Score every model against the same transcripts and terms from step 2. The leaderboard shows overall word error rate and separate scores for medical terms, drug names and doses.

[Step-by-step guide](docs/run-your-own.md#start-with-audio) · [Optional LLM review](docs/reference-judge.md#use-an-optional-judge) · [Score saved transcripts](docs/run-your-own.md#saved-transcripts)

[API keys](.env.example) · [Provider adapters](benchmark_adapters/README.md#provider-setup) · [Scoring method](METHODOLOGY.md) · [Contribute](CONTRIBUTING.md)

Maintained by [Omi](https://omi.health) · [MIT licence](LICENSE) · [Component notices](medical_scorer/PROVENANCE.md) · [Dataset credits and terms](medical_scorer/sources/README.md)

Corti MED-Term and Med-Dictate are from Nix et al., [*Symphony for Speech-to-Text: Supporting Real-Time Medical Voice Interfaces*](https://doi.org/10.48550/arXiv.2605.16545) (2026).
