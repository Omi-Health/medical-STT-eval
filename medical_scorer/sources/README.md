# Rebuild public English medical references

Run with Python 3.12. The scripts emit original English reference text and publisher annotations. Each source loader pins a revision. Install the optional loader dependencies first. Building a custom JSONL benchmark only needs the scorer dependencies.

```sh
python3.12 -m pip install -r requirements.txt
python3.12 manifest.py primock --root /path/to/medical-STT-eval > primock.jsonl
python3.12 manifest.py fareez --root /path/to/extracted/Fareez-Data > fareez.jsonl
python3.12 manifest.py eka > eka.jsonl
python3.12 manifest.py med-term > med-term.jsonl
python3.12 multimed.py > multimed.jsonl
python3.12 meddictate.py > optional-med-dictate.jsonl
```

The PriMock loader reads the pinned public Git objects. Fareez requires the original extracted folder containing `Clean Transcripts` and `Audio Recordings`. The hosted dataset loaders read the necessary Parquet columns. Source licences govern the generated files. Use the scorer's `reference_board.py prepare` with the first five files for the 8,899-row edition. Add the English formatted-note Med-Dictate file for the 8,923-row extended board. Append an independent local JSONL reference file in exactly the same way. Each resulting file has its own board fingerprint.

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
