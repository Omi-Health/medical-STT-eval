# Yoob-ASR-Pro v1 (medical) on PriMock57

- Model: Yoob-ASR-Pro v1 ([yoob.com](https://yoob.com)), through the public transcription API with `domain=medical`.
- Run: 2026-12-01, all 55 comparable consultations (`day1_consultation07` and `day3_consultation03` excluded, as for every other entry). One request per file, whole files, no chunking on the client.
- Request: `POST https://tts-api.yoob.com/v1/audio/transcriptions` with `model=yoob-asr-pro-v1`, `language=en`, `domain=medical`. No custom vocabulary, no prompt, no diarization.
- Scoring: the unmodified `evaluate/metrics_generator.py`, `evaluate/medical_wer.py` and `evaluate/comparison_generator.py` from this repository.

| Metric | Value |
|---|---:|
| WER | 8.47% |
| Canonical M-WER v2 | 2.38% (75 / 3,150 medical terms) |
| Drug M-WER | 6.01% (n=466) |
| Avg speed (client wall clock per file, one file at a time) | 17.7 s |

## Reproduce

```bash
export YOOB_API_KEY=...   # an API key from yoob.com
cd transcribe && python yoob_transcribe.py --audio_dir ../data/raw_audio --results_dir ../results --workers 1
cd .. && python evaluate/metrics_generator.py --model_name yoob-asr-pro-v1-medical
python evaluate/medical_wer.py --model yoob-asr-pro-v1-medical --output results/metrics/yoob-asr-pro-v1-medical_medical_wer.json
python evaluate/comparison_generator.py
```
