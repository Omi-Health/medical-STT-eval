# Results by dataset

[Combined leaderboards](../../README.md) · [Download counts](scores.csv) · [Scoring](#scoring)

| Dataset | Batch | Streaming |
| --- | --- | --- |
| PriMock57 | [57 consultations](#primock57-batch) | [Realtime](#primock57-realtime) |
| Fareez OSCE | [272 interviews](#fareez-osce-batch) | [Realtime](#fareez-osce-realtime) |
| Eka | [3,619 clips](#eka-batch) | [Realtime](#eka-realtime) |
| MultiMed | [4,751 clips](#multimed-batch) | [Realtime](#multimed-realtime) |
| MED-Term | [200 dictations](#med-term-formatted-dictation) | [Realtime](#med-term-realtime) |
| Med-Dictate | [24 notes](#med-dictate-formatted-dictation) | [Realtime](#med-dictate-realtime) |

Models are ordered by word error rate (WER). M-WER covers medical terms. The last three columns show errors per reference count. Lower is better.

The combined dictation leaderboard uses formatted batch results. The two realtime dictation tables score each provider’s final streamed transcript against the written notes. Rows marked **formatted** or **dictation** use the provider’s native realtime formatting option. The other providers return their standard transcript.

<!-- results -->

### PriMock57 batch

| Model | Returned | WER | M-WER | Drug edits | Amount misses | Dose errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Omi Medical 2 | 57/57 | 🥇 7.96% | 🥉 4.17% | 🥉 39/225 | 🥇 1/19 | 🥇 1/25 |
| ElevenLabs Scribe v3 | 57/57 | 🥈 8.27% | 🥇 3.95% | 🥇 32/225 | 🥇 1/19 | 🥇 1/25 |
| AssemblyAI 3.7 | 57/57 | 🥉 8.33% | 4.38% | 46/225 | 🥇 1/19 | 🥇 1/25 |
| Microsoft MAI-2.5 | 57/57 | 8.41% | 🥈 4.14% | 47/225 | 🥇 1/19 | 🥇 1/25 |
| Reson8 Rumble-2 | 57/57 | 8.45% | 4.82% | 46/225 | 🥇 1/19 | 🥇 1/25 |
| Soniox v6 | 57/57 | 8.98% | 4.80% | 55/225 | 🥇 1/19 | 🥇 1/25 |
| Google Chirp 3 | 57/57 | 8.99% | 4.63% | 41/225 | 3/19 | 2/25 |
| Deepgram Nova-3 Medical | 57/57 | 9.08% | 5.01% | 50/225 | 🥇 1/19 | 🥇 1/25 |
| Speechmatics Enhanced Medical | 57/57 | 9.22% | 4.94% | 41/225 | 🥇 1/19 | 2/25 |
| OpenAI GPT Transcribe | 57/57 | 11.14% | 4.87% | 🥉 39/225 | 🥇 1/19 | 🥇 1/25 |
| Voxtral Small Transcribe 3 | 57/57 | 11.53% | 4.34% | 🥈 37/225 | 🥇 1/19 | 🥇 1/25 |

### PriMock57 realtime

| Model | Returned | WER | M-WER | Drug edits | Amount misses | Dose errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reson8 Rumble-2 | 57/57 | 🥇 8.34% | 🥉 4.63% | 46/225 | 🥇 1/19 | 🥇 1/25 |
| Omi Medical 2 | 57/57 | 🥈 8.46% | 4.87% | 🥉 40/225 | 🥇 1/19 | 🥇 1/25 |
| ElevenLabs Scribe v3 Live | 57/57 | 🥉 8.85% | 5.16% | 49/225 | 2/19 | 2/25 |
| Speechmatics Enhanced Medical | 57/57 | 9.13% | 4.75% | 41/225 | 🥇 1/19 | 3/25 |
| Soniox v6 | 57/57 | 9.91% | 🥈 4.53% | 50/225 | 2/19 | 🥇 1/25 |
| Microsoft MAI-2 Streaming | 57/57 | 10.31% | 4.67% | 52/225 | 🥇 1/19 | 🥇 1/25 |
| AssemblyAI 3.7 | 57/57 | 10.46% | 5.11% | 🥈 37/225 | 2/19 | 3/25 |
| Deepgram Nova-3 Medical | 57/57 | 10.77% | 5.79% | 51/225 | 🥇 1/19 | 🥇 1/25 |
| OpenAI GPT Transcribe | 57/57 | 11.27% | 🥇 4.43% | 🥇 33/225 | 🥇 1/19 | 🥇 1/25 |
| Voxtral Mini Realtime 3 | 57/57 | 11.51% | 5.11% | 🥉 40/225 | 🥇 1/19 | 🥇 1/25 |
| Google Chirp 3 | 57/57 | 11.84% | 7.19% | 64/225 | 3/19 | 2/25 |

### Fareez OSCE batch

| Model | Returned | WER | M-WER | Drug edits | Amount misses | Dose errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Omi Medical 2 | 272/272 | 🥇 4.94% | 🥇 1.60% | 🥈 30/494 | 🥇 1/16 | 🥇 0/10 |
| Reson8 Rumble-2 | 272/272 | 🥈 5.43% | 1.82% | 49/494 | 🥇 1/16 | 🥇 0/10 |
| AssemblyAI 3.7 | 272/272 | 🥉 5.47% | 🥈 1.61% | 🥈 30/494 | 🥇 1/16 | 🥇 0/10 |
| Speechmatics Enhanced Medical | 272/272 | 5.71% | 1.98% | 35/494 | 🥇 1/16 | 🥇 0/10 |
| ElevenLabs Scribe v3 | 272/272 | 6.03% | 🥉 1.67% | 31/494 | 🥇 1/16 | 🥇 0/10 |
| Deepgram Nova-3 Medical | 272/272 | 6.34% | 1.87% | 🥇 29/494 | 🥇 1/16 | 🥇 0/10 |
| Soniox v6 | 272/272 | 6.44% | 1.78% | 36/494 | 🥇 1/16 | 🥇 0/10 |
| Microsoft MAI-2.5 | 272/272 | 6.49% | 1.68% | 40/494 | 🥇 1/16 | 🥇 0/10 |
| OpenAI GPT Transcribe | 272/272 | 6.52% | 1.81% | 31/494 | 2/16 | 🥇 0/10 |
| Voxtral Small Transcribe 3 | 272/272 | 6.77% | 2.06% | 48/494 | 🥇 1/16 | 🥇 0/10 |
| Google Chirp 3 | 271/272 | 7.84% | 2.85% | 37/494 | 🥇 1/16 | 🥇 0/10 |

### Fareez OSCE realtime

| Model | Returned | WER | M-WER | Drug edits | Amount misses | Dose errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Omi Medical 2 | 272/272 | 🥇 5.16% | 1.82% | 🥇 31/494 | 🥇 1/16 | 🥇 0/10 |
| Reson8 Rumble-2 | 272/272 | 🥈 5.44% | 1.83% | 52/494 | 🥇 1/16 | 🥇 0/10 |
| AssemblyAI 3.7 | 272/272 | 🥉 5.60% | 🥈 1.81% | 37/494 | 🥇 1/16 | 🥇 0/10 |
| Speechmatics Enhanced Medical | 272/272 | 5.84% | 1.86% | 🥈 32/494 | 🥇 1/16 | 1/10 |
| Microsoft MAI-2 Streaming | 272/272 | 6.03% | 🥇 1.75% | 🥉 36/494 | 🥇 1/16 | 🥇 0/10 |
| Soniox v6 | 272/272 | 6.55% | 🥉 1.82% | 🥉 36/494 | 🥇 1/16 | 🥇 0/10 |
| Deepgram Nova-3 Medical | 272/272 | 6.99% | 2.41% | 38/494 | 2/16 | 1/10 |
| Google Chirp 3 | 272/272 | 7.55% | 3.44% | 63/494 | 🥇 1/16 | 🥇 0/10 |
| ElevenLabs Scribe v3 Live | 268/272 | 8.21% | 3.70% | 43/494 | 🥇 1/16 | 2/10 |
| OpenAI GPT Transcribe | 272/272 | 10.37% | 12.33% | 38/494 | 🥇 1/16 | 🥇 0/10 |
| Voxtral Mini Realtime 3 | 261/272 | 10.52% | 5.53% | 67/494 | 🥇 1/16 | 🥇 0/10 |

### Eka batch

| Model | Returned | WER | M-WER | Drug edits | Amount misses | Dose errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Omi Medical 2 | 3,616/3,619 | 🥇 4.42% | 🥇 2.54% | 🥇 23/193 | 🥇 21/1,396 | 🥇 11/1,182 |
| Microsoft MAI-2.5 | 3,619/3,619 | 🥈 7.45% | 🥈 3.82% | 46/193 | 🥈 36/1,396 | 44/1,182 |
| Google Chirp 3 | 3,611/3,619 | 🥉 7.57% | 🥉 3.87% | 46/193 | 42/1,396 | 🥈 21/1,182 |
| ElevenLabs Scribe v3 | 3,619/3,619 | 7.78% | 3.94% | 48/193 | 🥉 37/1,396 | 🥉 30/1,182 |
| OpenAI GPT Transcribe | 3,619/3,619 | 8.06% | 4.33% | 74/193 | 58/1,396 | 41/1,182 |
| AssemblyAI 3.7 | 3,619/3,619 | 8.81% | 5.40% | 154/193 | 76/1,396 | 61/1,182 |
| Deepgram Nova-3 Medical | 3,619/3,619 | 9.16% | 4.24% | 🥈 31/193 | 118/1,396 | 84/1,182 |
| Reson8 Rumble-2 | 3,619/3,619 | 9.28% | 5.12% | 122/193 | 93/1,396 | 78/1,182 |
| Speechmatics Enhanced Medical | 3,619/3,619 | 9.71% | 3.91% | 🥉 40/193 | 123/1,396 | 121/1,182 |
| Soniox v6 | 3,619/3,619 | 10.16% | 5.85% | 92/193 | 76/1,396 | 83/1,182 |
| Voxtral Small Transcribe 3 | 3,619/3,619 | 11.38% | 5.76% | 57/193 | 172/1,396 | 161/1,182 |

### Eka realtime

| Model | Returned | WER | M-WER | Drug edits | Amount misses | Dose errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Omi Medical 2 | 3,619/3,619 | 🥇 4.57% | 🥇 2.54% | 🥇 23/193 | 🥇 22/1,396 | 🥇 11/1,182 |
| Google Chirp 3 | 3,619/3,619 | 🥈 7.73% | 🥉 3.96% | 47/193 | 🥈 42/1,396 | 🥈 22/1,182 |
| Microsoft MAI-2 Streaming | 3,619/3,619 | 🥉 7.76% | 🥈 3.86% | 47/193 | 🥉 43/1,396 | 65/1,182 |
| OpenAI GPT Transcribe | 3,619/3,619 | 8.23% | 4.37% | 81/193 | 60/1,396 | 48/1,182 |
| AssemblyAI 3.7 | 3,619/3,619 | 8.60% | 5.32% | 161/193 | 55/1,396 | 🥉 46/1,182 |
| ElevenLabs Scribe v3 Live | 3,619/3,619 | 8.90% | 4.61% | 82/193 | 63/1,396 | 52/1,182 |
| Reson8 Rumble-2 | 3,619/3,619 | 9.16% | 5.27% | 139/193 | 82/1,396 | 70/1,182 |
| Speechmatics Enhanced Medical | 3,619/3,619 | 9.73% | 4.13% | 44/193 | 132/1,396 | 137/1,182 |
| Voxtral Mini Realtime 3 | 3,618/3,619 | 10.60% | 4.55% | 🥉 43/193 | 86/1,396 | 150/1,182 |
| Deepgram Nova-3 Medical | 3,619/3,619 | 10.66% | 5.32% | 🥈 34/193 | 131/1,396 | 83/1,182 |
| Soniox v6 | 3,619/3,619 | 15.40% | 8.51% | 67/193 | 135/1,396 | 149/1,182 |

### MultiMed batch

| Model | Returned | WER | M-WER | Drug edits | Amount misses | Dose errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Microsoft MAI-2.5 | 4,751/4,751 | 🥇 13.24% | 🥇 12.56% | 11/77 | 🥉 20/158 | 🥇 1/21 |
| Voxtral Small Transcribe 3 | 4,751/4,751 | 🥈 13.31% | 13.07% | 🥇 8/77 | 🥉 20/158 | 🥇 1/21 |
| OpenAI GPT Transcribe | 4,751/4,751 | 🥉 13.40% | 🥉 12.96% | 🥈 9/77 | 21/158 | 🥇 1/21 |
| Reson8 Rumble-2 | 4,751/4,751 | 13.74% | 13.57% | 10/77 | 🥉 20/158 | 2/21 |
| Omi Medical 2 | 4,749/4,751 | 13.76% | 13.31% | 🥈 9/77 | 🥇 19/158 | 🥇 1/21 |
| AssemblyAI 3.7 | 4,751/4,751 | 13.85% | 13.59% | 10/77 | 🥇 19/158 | 🥇 1/21 |
| ElevenLabs Scribe v3 | 4,751/4,751 | 13.99% | 🥈 12.78% | 10/77 | 🥉 20/158 | 2/21 |
| Speechmatics Enhanced Medical | 4,751/4,751 | 14.46% | 13.25% | 🥈 9/77 | 22/158 | 🥇 1/21 |
| Google Chirp 3 | 4,744/4,751 | 14.51% | 13.53% | 🥈 9/77 | 21/158 | 🥇 1/21 |
| Soniox v6 | 4,751/4,751 | 14.69% | 14.08% | 13/77 | 22/158 | 2/21 |
| Deepgram Nova-3 Medical | 4,751/4,751 | 14.74% | 13.13% | 12/77 | 23/158 | 🥇 1/21 |

### MultiMed realtime

| Model | Returned | WER | M-WER | Drug edits | Amount misses | Dose errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Microsoft MAI-2 Streaming | 4,751/4,751 | 🥇 12.93% | 🥇 12.92% | 🥉 10/77 | 21/158 | 2/21 |
| AssemblyAI 3.7 | 4,751/4,751 | 🥈 13.29% | 13.41% | 11/77 | 🥈 20/158 | 2/21 |
| OpenAI GPT Transcribe | 4,751/4,751 | 🥉 13.48% | 🥈 12.94% | 11/77 | 21/158 | 🥇 1/21 |
| Omi Medical 2 | 4,751/4,751 | 13.76% | 13.27% | 🥇 8/77 | 🥇 19/158 | 🥇 1/21 |
| Reson8 Rumble-2 | 4,751/4,751 | 14.11% | 14.14% | 🥉 10/77 | 🥈 20/158 | 2/21 |
| Voxtral Mini Realtime 3 | 4,748/4,751 | 14.39% | 14.26% | 16/77 | 🥈 20/158 | 🥇 1/21 |
| Speechmatics Enhanced Medical | 4,751/4,751 | 14.56% | 🥉 13.15% | 🥇 8/77 | 22/158 | 5/21 |
| Google Chirp 3 | 4,751/4,751 | 14.86% | 13.74% | 14/77 | 21/158 | 🥇 1/21 |
| Soniox v6 | 4,751/4,751 | 14.88% | 14.14% | 11/77 | 22/158 | 2/21 |
| ElevenLabs Scribe v3 Live | 4,750/4,751 | 14.88% | 13.80% | 12/77 | 🥈 20/158 | 🥇 1/21 |
| Deepgram Nova-3 Medical | 4,751/4,751 | 15.61% | 13.86% | 12/77 | 25/158 | 🥇 1/21 |

### MED-Term formatted dictation

| Model | Returned | WER | M-WER | Drug edits | Amount misses | Dose errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Omi Medical 2 · formatted | 200/200 | 🥇 3.45% | 1.04% | 1/9 | 🥇 0/38 | 2/17 |
| Deepgram Nova-3 Medical · dictation | 200/200 | 🥈 6.05% | 🥈 0.84% | 🥇 0/9 | 10/38 | 5/17 |
| Omi Medical 2 · standard | 200/200 | 🥉 8.30% | 1.04% | 1/9 | 🥇 0/38 | 1/17 |
| ElevenLabs Scribe v3 · transcript edit | 196/200 | 9.25% | 7.62% | 🥇 0/9 | 🥇 0/38 | 🥇 0/17 |
| ElevenLabs Scribe v3 · standard | 200/200 | 10.31% | 🥇 0.80% | 🥇 0/9 | 🥇 0/38 | 🥇 0/17 |
| OpenAI GPT Transcribe · standard | 200/200 | 13.63% | 1.36% | 4/9 | 3/38 | 🥇 0/17 |
| OpenAI GPT Transcribe · formatting prompt | 200/200 | 14.65% | 1.60% | 4/9 | 3/38 | 🥇 0/17 |
| Deepgram Nova-3 Medical · standard | 200/200 | 15.73% | 🥉 1.00% | 🥇 0/9 | 5/38 | 1/17 |

### MED-Term realtime

| Model | Returned | WER | M-WER | Drug edits | Amount misses | Dose errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Omi Medical 2 · formatted | 200/200 | 🥇 3.59% | 🥉 1.12% | 1/9 | 🥇 0/38 | 🥇 0/17 |
| Deepgram Nova-3 Medical · dictation | 200/200 | 🥈 6.69% | 1.60% | 1/9 | 13/38 | 6/17 |
| Microsoft MAI-2 Streaming | 200/200 | 🥉 12.38% | 1.16% | 🥇 0/9 | 2/38 | 🥇 0/17 |
| AssemblyAI 3.7 | 200/200 | 12.65% | 1.24% | 4/9 | 🥇 0/38 | 🥇 0/17 |
| OpenAI GPT Transcribe | 200/200 | 13.64% | 🥈 1.08% | 4/9 | 3/38 | 🥇 0/17 |
| Soniox v6 | 200/200 | 15.62% | 1.28% | 3/9 | 🥇 0/38 | 🥇 0/17 |
| Voxtral Mini Realtime 3 | 200/200 | 15.83% | 🥇 1.04% | 🥇 0/9 | 3/38 | 🥇 0/17 |
| Google Chirp 3 | 200/200 | 16.12% | 1.60% | 🥇 0/9 | 3/38 | 3/17 |
| Reson8 Rumble-2 | 200/200 | 16.15% | 1.64% | 5/9 | 3/38 | 🥇 0/17 |
| Speechmatics Enhanced Medical | 200/200 | 16.19% | 🥉 1.12% | 🥇 0/9 | 3/38 | 🥇 0/17 |
| ElevenLabs Scribe v3 Live | 200/200 | 16.60% | 1.36% | 🥇 0/9 | 3/38 | 🥇 0/17 |

### Med-Dictate formatted dictation

| Model | Returned | WER | M-WER | Drug edits | Amount misses | Dose errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Omi Medical 2 · formatted | 24/24 | 🥇 4.21% | 🥇 2.49% | 1/34 | 🥇 4/79 | 🥇 0/31 |
| Deepgram Nova-3 Medical · dictation | 24/24 | 🥈 6.83% | 🥈 2.75% | 1/34 | 20/79 | 1/31 |
| OpenAI GPT Transcribe · standard | 24/24 | 🥉 11.55% | 🥉 3.27% | 🥇 0/34 | 🥉 12/79 | 🥇 0/31 |
| Omi Medical 2 · standard | 24/24 | 11.97% | 4.45% | 1/34 | 🥈 7/79 | 🥇 0/31 |
| ElevenLabs Scribe v3 · transcript edit | 24/24 | 13.97% | 5.89% | 🥇 0/34 | 🥉 12/79 | 🥇 0/31 |
| OpenAI GPT Transcribe · formatting prompt | 24/24 | 15.49% | 7.72% | 🥇 0/34 | 🥉 12/79 | 🥇 0/31 |
| ElevenLabs Scribe v3 · standard | 24/24 | 32.30% | 26.83% | 🥇 0/34 | 🥉 12/79 | 🥇 0/31 |
| Deepgram Nova-3 Medical · standard | 24/24 | 38.21% | 31.41% | 1/34 | 16/79 | 🥇 0/31 |

### Med-Dictate realtime

| Model | Returned | WER | M-WER | Drug edits | Amount misses | Dose errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Omi Medical 2 · formatted | 24/24 | 🥇 5.93% | 4.58% | 1/34 | 🥇 3/79 | 🥇 0/31 |
| Deepgram Nova-3 Medical · dictation | 24/24 | 🥈 9.17% | 🥉 3.93% | 1/34 | 20/79 | 1/31 |
| OpenAI GPT Transcribe | 24/24 | 🥉 11.61% | 🥈 3.53% | 🥇 0/34 | 14/79 | 🥇 0/31 |
| AssemblyAI 3.7 | 24/24 | 14.05% | 🥇 1.83% | 🥇 0/34 | 🥉 10/79 | 🥇 0/31 |
| Microsoft MAI-2 Streaming | 24/24 | 21.93% | 16.23% | 1/34 | 12/79 | 🥇 0/31 |
| Google Chirp 3 | 24/24 | 34.14% | 29.58% | 🥇 0/34 | 12/79 | 🥇 0/31 |
| Soniox v6 | 24/24 | 34.64% | 30.63% | 1/34 | 🥇 3/79 | 🥇 0/31 |
| Speechmatics Enhanced Medical | 24/24 | 34.91% | 30.24% | 🥇 0/34 | 13/79 | 🥇 0/31 |
| Voxtral Mini Realtime 3 | 24/24 | 35.57% | 31.68% | 2/34 | 12/79 | 🥇 0/31 |
| Reson8 Rumble-2 | 24/24 | 35.89% | 29.71% | 2/34 | 12/79 | 🥇 0/31 |
| ElevenLabs Scribe v3 Live | 24/24 | 36.13% | 25.00% | 🥇 0/34 | 15/79 | 🥇 0/31 |

<!-- /results -->

## Scoring

- **M-WER and WER** count substitutions, deletions and insertions per reference medical term or word.
- **Drug edits** count changed, missing and added medication names per reference mention.
- **Amount misses** count missing number and unit pairs, including measurements.
- **Dose errors** count wrong or missing medication quantities in sequence. The CSV lists unverifiable predictions separately.

The [combined tables](../../README.md) pool counts before division. For example, a dataset with 1,000 reference drug names has ten times the weight of one with 100 in the drug column. Each system must cover the same planned datasets. The order uses unrounded WER. Equal scores share a rank.

## Coverage

These runs used the original public references and saved API responses from November and December 2026. The [website evaluation](https://omi.health/benchmark) uses a different selection of recordings and references.

**Returned** counts responses, including valid empty transcripts. A failed request counts as an empty transcript when scoring a full run.

**Realtime** measures the final transcript. Omi Medical 2 used the `omi-medical-1` API alias during these runs. We scored the text returned even when the API marked an interval for review. The [CSV](scores.csv) records those counts under `review_flagged`. The local capture tool rejects incomplete records by default.

**Batch dictation** compares the provider’s formatted text with the written reference. Only the formatted rows enter the combined dictation table. Deepgram uses dictation mode, ElevenLabs adds a paid transcript edit, Omi uses formatted mode and OpenAI uses a formatting prompt. Normalized error rates do not measure exact punctuation or layout.

**Realtime dictation** requests formatted output where the provider documents a realtime option for the same model: Omi with `dictation: formatted` and Deepgram with `dictation=true`. The other providers return their standard final transcript.

The dose scorer can miss `mg per kilogram` when the reference uses `mg/kg`. This accounts for both flagged doses in Omi’s formatted MED-Term batch run. The table shows the original scores.

## Reproduce the tables

Run `python3.12 docs/results/render.py --check` from the repository root to verify the main and per-dataset tables against [scores.csv](scores.csv). Omit `--check` to rebuild those tables. [Reference fingerprints](../../medical_scorer/sources/editions.json) · [Provider settings](../../benchmark_adapters/) · [Run your own comparison](../run-your-own.md)

Corti MED-Term and Med-Dictate by Nix et al., [*Symphony for Speech-to-Text: Supporting Real-Time Medical Voice Interfaces*](https://doi.org/10.48550/arXiv.2605.16545) (2026). [Dataset credits and terms](../../medical_scorer/sources/README.md)
