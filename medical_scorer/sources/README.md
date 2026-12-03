# Rebuild public English medical references

Run with Python 3.12. The scripts emit original English reference text and publisher annotations. Each source loader pins a revision. Install the optional loader dependencies first. Building a custom JSONL benchmark only needs the scorer dependencies.

```sh
python3.12 -m pip install -r requirements.txt
python3.12 manifest.py primock --root /path/to/medical-STT-eval > primock.jsonl
python3.12 manifest.py fareez > fareez.jsonl
python3.12 manifest.py eka > eka.jsonl
python3.12 manifest.py med-term > med-term.jsonl
python3.12 multimed.py > multimed.jsonl
python3.12 meddictate.py > optional-med-dictate.jsonl
```

The PriMock loader uses checked-out reference files or pinned public source URLs and verifies each text digest. Fareez reads transcripts by range from the original Figshare ZIP. Pass `--root` to use a local extracted Data folder. The hosted dataset loaders read the necessary Parquet columns. Source licences govern the generated files. Use the scorer's `reference_board.py prepare` with the first five files for the 8,899-row edition. Add the English formatted-note Med-Dictate file for the 8,923-row extended board. Append an independent local JSONL reference file in exactly the same way. Each resulting file has its own board fingerprint.

| Corpus | English rows | Sources and conditions |
|---|---:|---|
| PriMock57 | 57 | Babylon Health, simulated primary-care consultations. The historical 55-session subset is identified separately. [PriMock57](https://github.com/babylonhealth/primock57) |
| Fareez OSCE | 272 | Fareez et al., simulated patient interviews. Use the original v1 deposit. [Figshare](https://doi.org/10.6084/m9.figshare.16550013.v1) |
| Eka | 3,619 | Eka Care ASR evaluation set. Keep the published clinical entity spans and their source offsets. [Pinned dataset](https://huggingface.co/datasets/ekacare/eka-medical-asr-evaluation-dataset/tree/433e66037c8aebb8f396b938624a5ab6afc4ca36) |
| MED-Term | 200 | Corti, *Med-Term*. This view uses the formatted reference with the publisher's clinical and formatting targets. Evaluate a frozen system under the dataset licence. [Dataset and attribution](https://huggingface.co/datasets/corti/med-term) · [Licence](https://huggingface.co/datasets/corti/med-term/blob/478865727c56f3b17ce20ee6c5e11f84f16676be/LICENCE.md) |
| MultiMed | 4,751 | Official English test split. Report known training exposure when comparing systems. [Pinned dataset](https://huggingface.co/datasets/leduckhai/MultiMed/tree/459d0ab6db332904f9d7b76a8baabf3333958fa8) |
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

The [compressed JSONL catalog](audio_sources.jsonl.gz) holds 8,923 public IDs, original source locations, source SHA-256 and benchmark WAV SHA-256. It contains no audio or transcripts. Run these commands from this directory. `fetch` emits a JSONL row with the local audio path, dataset, ID, task and wire checksum; save it for a batch adapter. For realtime the WAV is the input to the streaming adapter's separately documented PCM packetizer.

```sh
python audio.py manifest --dataset eka-en > eka-audio-index.jsonl
python audio.py fetch primock/day1_consultation01 /tmp/consultation.wav > inputs.jsonl
python audio.py fetch med-dictate/sample_1 /tmp/note.wav >> inputs.jsonl
python audio.py fetch-set med-dictate-en-formatted /tmp/note-samples --limit 2 > two-inputs.jsonl
python tasks.py optional-med-dictate.jsonl --form spoken > literal-notes.jsonl
python tasks.py optional-med-dictate.jsonl --form formatted > formatted-notes.jsonl
```

PriMock uses the exact mixed WAVs in the original benchmark repository. Pass `--source-root /path/to/checkout` to read an existing copy. The catalog's source hashes equal the 57 Git LFS object IDs. Fareez reads one MP3 by range from the original Figshare ZIP; for repeated use, `python audio.py fareez-zip Data.zip` downloads the archive once and verifies the publisher's checksum. Pass `--fareez-zip Data.zip` to reuse it. Eka, MultiMed and the two Corti corpora read the pinned Parquet audio through Hugging Face. Review the publisher terms before use. [Corti MED-Term terms](https://huggingface.co/datasets/corti/med-term/blob/478865727c56f3b17ce20ee6c5e11f84f16676be/LICENCE.md) · [Corti Med-Dictate terms](https://huggingface.co/datasets/corti/med-dictate/blob/2a840558d221b4f306c52419d58f93270ea599bb/LICENCE.md)

The historical WAVs use signed 16-bit mono PCM at 16 kHz. Their container metadata is part of the wire checksum. On first use Docker downloads the pinned Linux/amd64 FFmpeg 4.4 image. Set `--decoder local` to try a local FFmpeg installation; the same hash check applies. FFmpeg 7 produced small PCM differences on several codecs in a cross-platform check. A checksum mismatch stops the capture before any vendor call.
