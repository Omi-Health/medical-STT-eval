# Rebuild public English medical references

To fetch matching audio and references, call providers and score their transcripts in one command, [choose a public dataset](../../docs/run-your-own.md#public-datasets).

Run with Python 3.12 from this directory. The loaders fetch English references from pinned Hugging Face revisions. Install the following dependencies only if you use these loaders.

```sh
python3.12 -m pip install -r requirements.txt
python3.12 manifest.py primock > primock.jsonl
python3.12 manifest.py fareez > fareez.jsonl
python3.12 manifest.py eka > eka.jsonl
python3.12 manifest.py med-term > med-term.jsonl
python3.12 multimed.py > multimed.jsonl
python3.12 meddictate.py > optional-med-dictate.jsonl
```

PriMock57 and Fareez use Omi's text-only reference files. The other loaders read selected Parquet columns from the publishers. To use a local copy, pass `--root` to `manifest.py primock` with the benchmark checkout or to `manifest.py fareez` with the extracted `Data` folder.

Use the first five files for the 8,899-row edition. Add the formatted Med-Dictate notes for the 8,923-row edition. Each dataset's terms apply to the downloaded files.

PriMock57 and Fareez OSCE each have one complete `test` split on Hugging Face.

| Corpus | English rows | Sources and conditions |
|---|---:|---|
| [PriMock57](https://huggingface.co/datasets/omi-health/primock57) | 57 | Simulated primary care consultations from [Babylon Health](https://github.com/babylonhealth/primock57) (CC BY 4.0). Omi mixed the speaker channels and cleaned the transcripts. |
| [Fareez OSCE](https://huggingface.co/datasets/omi-health/fareez-osce) | 272 | Simulated interviews from [Fareez et al., Figshare v1](https://doi.org/10.6084/m9.figshare.16550013.v1) (CC0 1.0). Omi paired the original MP3s with transcripts and speaker turns. |
| Eka | 3,619 | Eka Care ASR evaluation set. Keep the published clinical entity spans and their source offsets. [Pinned dataset](https://huggingface.co/datasets/ekacare/eka-medical-asr-evaluation-dataset/tree/433e66037c8aebb8f396b938624a5ab6afc4ca36) |
| MED-Term | 200 | Corti, *Med-Term*. This view uses the formatted reference with the publisher's clinical and formatting targets. Evaluate a frozen system under the dataset licence. [Dataset and attribution](https://huggingface.co/datasets/corti/med-term) · [Licence](https://huggingface.co/datasets/corti/med-term/blob/478865727c56f3b17ce20ee6c5e11f84f16676be/LICENCE.md) |
| MultiMed | 4,751 | Official English test split. [Pinned dataset](https://huggingface.co/datasets/leduckhai/MultiMed/tree/459d0ab6db332904f9d7b76a8baabf3333958fa8) |
| Med-Dictate, extended board | 24 | Corti, *Med-Dictate*. The formatted note is one view of each recording. The spoken-word transcript is a different reference and should be scored separately. [Dataset and attribution](https://huggingface.co/datasets/corti/med-dictate) · [Licence](https://huggingface.co/datasets/corti/med-dictate/blob/2a840558d221b4f306c52419d58f93270ea599bb/LICENCE.md) |

For both Corti datasets cite Nix et al., *Symphony for Speech-to-Text: Supporting Real-Time Medical Voice Interfaces* (2026). Follow the attribution and frozen-model evaluation conditions for each Corti corpus. [MED-Term paper](https://doi.org/10.48550/arXiv.2605.16545) · [Med-Dictate citation](https://huggingface.co/datasets/corti/med-dictate#citation)


## Reproduce the reference fingerprint

From the source-loader directory, run the five generation commands above and then:

```sh
python ../reference_board.py prepare primock.jsonl fareez.jsonl eka.jsonl med-term.jsonl multimed.jsonl --out board.json
python ../reference_board.py audit board.json > audit.json
python -c 'import json; a=json.load(open("audit.json")); e=json.load(open("editions.json")); assert a["profile_sha256"]==e["profile_sha256"] and a["board_sha256"]==e["editions"]["five-corpus"]["board_sha256"]; print("reference board matches")'
```

The checksums in [editions.json](editions.json) cover every prepared reference and the clinical rules. The optional sixth-corpus checksum includes the formatted Med-Dictate notes. Adding a local dataset or reviewed annotation produces a new board checksum. Reproduce the published component first, then report component and combined results for your own edition.

## Fetch the same audio

The [compressed JSONL catalog](audio_sources.jsonl.gz) lists the pinned Hugging Face repository, revision, Parquet file and row for each recording. It includes SHA-256 checksums for both the source audio and the benchmark WAV. Save the JSONL output from `fetch` as input for a batch or streaming adapter.

```sh
python audio.py manifest --dataset eka-en > eka-audio-index.jsonl
python audio.py fetch primock/day1_consultation01 /tmp/consultation.wav > inputs.jsonl
python audio.py fetch fareez/CAR0001 /tmp/interview.wav >> inputs.jsonl
python audio.py fetch med-dictate/sample_1 /tmp/note.wav >> inputs.jsonl
python audio.py fetch-set med-dictate-en-formatted /tmp/note-samples --limit 2 > two-inputs.jsonl
python tasks.py optional-med-dictate.jsonl --form spoken > literal-notes.jsonl
python tasks.py optional-med-dictate.jsonl --form formatted > formatted-notes.jsonl
```

All six datasets use Hugging Face by default. To reuse local audio, pass `--source-root` with a PriMock checkout or an extracted Fareez `Data` folder. You can also download the original Fareez archive with `python audio.py fareez-zip Data.zip` and pass `--fareez-zip Data.zip` to `fetch` or `fetch-set`.

The historical WAVs use signed 16-bit mono PCM at 16 kHz. Their container metadata is part of the wire checksum. On first use Docker downloads the pinned Linux/amd64 FFmpeg 4.4 image. Set `--decoder local` to try a local FFmpeg installation; the same hash check applies. FFmpeg 7 produced small PCM differences on several codecs in a cross-platform check. A checksum mismatch stops the capture before any vendor call.
