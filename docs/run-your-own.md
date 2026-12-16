# Run your own benchmark

[Rerun a published comparison](#public-datasets) · [Test your recordings](#start-with-audio) · [Score saved transcripts](#saved-transcripts)

## Set up

Run these commands from the repository root with Python 3.12. If you already have model outputs, [skip straight to scoring](#saved-transcripts).

```sh
python3.12 -m pip install -r medical_scorer/requirements.txt -r benchmark_adapters/requirements.txt
cp -n .env.example .env
```

The examples use `OMI_API_KEY` and `ELEVENLABS_API_KEY` in [`.env.example`](../.env.example). Fill them in when you’re ready to transcribe. You can [get an Omi key](https://console.omi.health/) with [25 free audio hours per month](https://omi.health/pricing). Other providers set their own prices.

The `--vendor` and `--vendors` options send audio to the providers you select and may incur charges. Use recordings you have permission to share. The speech APIs receive the audio without the reference transcript. Keep `.env` and `runs/` private. Git ignores both.

<a id="public-datasets"></a>

## Rerun a published comparison

Every published table can be rerun with the same code. The runner downloads the recordings and references, calls the providers you choose and scores the returned transcripts locally. The examples use Fareez OSCE. Any dataset below works the same way.

**1. Try two recordings first.** After [setup](#set-up), install the public dataset loaders.

```sh
python3.12 -m pip install -r medical_scorer/sources/requirements.txt
python3.12 -m benchmark_adapters.run --dataset fareez --limit 2 --mode batch \
  --vendors omi elevenlabs --env-file .env --out runs/fareez-sample
```

Open `runs/fareez-sample/leaderboard.md`. You’ll also find the transcripts in `omi.jsonl` and `elevenlabs.jsonl`. To check the download first, omit `--vendors omi elevenlabs`. That prepares the files without calling either speech API.

**2. Run the full dataset.** This is a fresh run, including the two sample recordings.

```sh
python3.12 -m benchmark_adapters.run --dataset fareez --mode batch \
  --vendors omi elevenlabs --env-file .env --out runs/fareez-batch
```

Compare `runs/fareez-batch/leaderboard.md` with the [published table](results/README.md#fareez-osce-batch). Providers update their models, so a fresh run can differ slightly from the original. To check just the arithmetic using the saved counts, [verify the tables offline](results/README.md#reproduce-the-tables).

**3. Change the dataset or mode.** Replace `fareez` with a name below. Choose a fresh output folder whenever you change the dataset, number of recordings, providers or mode.

| Dataset | Use with `--dataset` | Reference loader |
| --- | --- | --- |
| PriMock57 | `primock` | [Consultations](../medical_scorer/sources/manifest.py) |
| Fareez OSCE | `fareez` | [Clinical interviews](../medical_scorer/sources/manifest.py) |
| Eka | `eka` | [English recordings](../medical_scorer/sources/manifest.py) |
| MultiMed | `multimed` | [English recordings](../medical_scorer/sources/multimed.py) |
| MED-Term | `med-term` | [Dictated terms](../medical_scorer/sources/manifest.py) |
| Med-Dictate | `med-dictate` | [Written notes](../medical_scorer/sources/meddictate.py) |

- **Batch** uses `--mode batch` to transcribe each file as a whole.
- **Realtime** uses `--mode live` to stream audio at speaking speed. Install FFmpeg first.
- **Formatted dictation** uses `--mode dictation` for batch or `--mode live-dictation` for streaming to compare the finished text with written references. Use MED-Term, Med-Dictate or your own dictated notes. Check [provider settings and extra charges](../benchmark_adapters/README.md#provider-setup).
- **Realtime dictation tables.** Omi and Deepgram have native realtime dictation, so run them with `--mode live-dictation`. The other providers have no realtime formatting option and stop with an error in that mode. Run them with `--mode live` in a separate output folder, then [score the files together](#saved-transcripts). That is how the published realtime dictation tables compare providers.

PriMock57 uses WAV files directly. The other datasets need FFmpeg to decode the published audio. If Docker is installed, the runner uses a pinned FFmpeg image and reproduces our files byte for byte. Otherwise it uses your local FFmpeg, which can differ in the last bits of some files without changing the recording. The [audio loader](../medical_scorer/sources/audio.py) checks every download against the published checksum. See [dataset terms and downloads](../medical_scorer/sources/README.md).

### Check a combined leaderboard

For batch and realtime, run PriMock57, Fareez OSCE, Eka and MultiMed separately with the same providers and mode. Combine the saved files and [score them together](#saved-transcripts). This weights each word equally across the four datasets. Averaging the four percentages would give a different result.

For example, after completing all four batch runs in the folders below, these commands create one comparison without any new API calls.

```sh
mkdir -p runs/combined
for file in refs omi elevenlabs
do
  cat "runs/primock-batch/$file.jsonl" "runs/fareez-batch/$file.jsonl" \
      "runs/eka-batch/$file.jsonl" "runs/multimed-batch/$file.jsonl" > "runs/combined/$file.jsonl"
done
python3.12 medical_scorer/leaderboard.py runs/combined/refs.jsonl \
  Omi=runs/combined/omi.jsonl ElevenLabs=runs/combined/elevenlabs.jsonl
```

For the dictation leaderboard, combine the two formatted dictation runs instead. The local scorer requires complete predictions. The published tables count a failed request as an empty transcript and show [how many recordings each provider returned](results/README.md#coverage).

<a id="start-with-audio"></a>

## Test your own recordings

Follow the [setup instructions](#set-up) once. You can do the first two steps entirely on your computer.

### 1. Prepare your dataset

Put your English WAV files in `runs/clinic/`. In the same folder, create `refs.jsonl` with one line per recording. The reference is the transcript you know is correct.

```json
{"dataset":"clinic","id":"1","language":"en","audio":"visit-1.wav","reference":"She takes metformin 500 mg twice daily."}
```

Give each recording a unique ID. Paths are relative to `refs.jsonl`. Use 16 kHz mono, 16-bit PCM WAV to match the public datasets. For formatted dictation, use the written text you expect after applying spoken commands.

### 2. Find the medical terms

Run the [scorer](../medical_scorer/reference_board.py) on your reference transcripts. It uses a medical vocabulary and rules to identify terms, medications and doses. This step needs no API keys.

```sh
python3.12 -m benchmark_adapters.run --refs runs/clinic/refs.jsonl --out runs/clinic-batch
python3.12 medical_scorer/reference_board.py audit runs/clinic-batch/board.json
```

The first command saves the transcripts and detected terms in `board.json`. It also creates `files.jsonl`, a list of audio files for the speech APIs. The second command shows how many terms, drugs and doses the scorer found.

To see what it picked up in the first recording, run the command below. In our example, you should see metformin and a dose of 500 mg.

```sh
python3.12 medical_scorer/reference_board.py inspect runs/clinic-batch/board.json clinic 1
```

**Optional LLM review.** A new drug name might be missing from the vocabulary. [Ask an LLM to look for additional medications, doses and frequencies](reference-judge.md#use-an-optional-judge), then review the suggestions before you run any speech models. The scorer reports approved terms separately so you can still compare the standard scores.

### 3. Transcribe the audio

Add your keys to `.env`. The example runs Omi Medical 2 and ElevenLabs on the same audio. Replace `omi elevenlabs` with any [providers you want to test](../benchmark_adapters/README.md#provider-setup). You can start with just `omi`.

```sh
for provider in omi elevenlabs
do
  python3.12 -m benchmark_adapters capture runs/clinic-batch/files.jsonl \
    "runs/clinic-batch/$provider.jsonl" --vendor "$provider" --mode batch \
    --env-file .env --edition run-1 --store runs/clinic-batch/receipts || break
done
```

Each [adapter](../benchmark_adapters/providers/) saves one transcript per recording in its provider’s file. For realtime, install FFmpeg, use `--mode live` and keep the output in a separate folder. For written dictation, add `--dictation formatted` in either mode with a [supported provider](../benchmark_adapters/README.md#provider-setup).

### 4. Compare the results

Use the same `board.json` you prepared in step 2. Include one file for each provider you ran. Scoring is local, so you can repeat it without paying for another transcription.

```sh
python3.12 medical_scorer/leaderboard.py --board runs/clinic-batch/board.json \
  Omi=runs/clinic-batch/omi.jsonl ElevenLabs=runs/clinic-batch/elevenlabs.jsonl
```

The table shows overall word error rate, medical word error rate, drug errors and dose errors. If you approved extra terms, a second table shows how often each model kept them. To inspect individual mistakes, run the following for any provider.

```sh
python3.12 medical_scorer/reference_board.py score runs/clinic-batch/board.json runs/clinic-batch/omi.jsonl --explain
```

## Saved transcripts

If you’ve already transcribed the recordings, you only need the scorer, the checked references and one prediction file per model. No API keys or audio files are required. You can also [download just the public references](../medical_scorer/sources/README.md).

Use the same `dataset` and `id` in all files. For example, the [clinic recording above](#start-with-audio) would have this row in `runs/clinic/model-a.jsonl` if the model heard “50 mg” instead of “500 mg”.

```json
{"dataset":"clinic","id":"1","status":"ok","prediction":"She takes metformin 50 mg twice daily."}
```

```sh
python3.12 -m pip install -r medical_scorer/requirements.txt
python3.12 medical_scorer/leaderboard.py runs/clinic/refs.jsonl A=runs/clinic/model-a.jsonl
```

Add `B=runs/clinic/model-b.jsonl` to compare a second model. You can also add `--terms` or `--annotations runs/approved.jsonl`. Every model needs one result per recording. An empty successful transcript counts as deletions. For failed or missing requests, [check coverage](../METHODOLOGY.md#scoring-and-eligibility).

### Try the scorer offline

Run `python3.12 medical_scorer/leaderboard.py` without arguments to score [two sets of saved predictions](../medical_scorer/examples/) against five short examples. One set swaps metformin for metoprolol. The other changes doses.

[Scoring method](../METHODOLOGY.md) · [Provider adapters](../benchmark_adapters/) · [Inspect reference terms](reference-judge.md)
