# Audio-reviewed reference decisions

Edition `2026-12-03.1` provides a supplementary clinical and named-drug comparison. The headline uses the original references. Historical review began with selected recognizer disagreements, so these decisions have partial coverage. Comparing model ranks on these few reviewed errors would overstate the evidence.

| Source | Reference decisions | Original material |
|---|---:|---|
| PriMock57 | 22 | Papadopoulos Korfiatis et al., Babylon Health, CC BY 4.0. The overlay contains short excerpts and Omi's corrections to the cleaned transcripts. [Dataset](https://github.com/babylonhealth/primock57) · [Licence](https://github.com/babylonhealth/primock57/blob/main/LICENSE.md) |
| Fareez OSCE | 2 | Fareez et al., v1 simulated interviews, CC0. [Deposit](https://doi.org/10.6084/m9.figshare.16550013.v1) |
| MultiMed English | 2 | Lê et al., English test split, dataset card labelled MIT. [Pinned dataset](https://huggingface.co/datasets/leduckhai/MultiMed/tree/459d0ab6db332904f9d7b76a8baabf3333958fa8) |

## Reproduce the scores

Run from `medical_scorer` in the same pinned environment as the headline scorer. Each prediction row supplies the dataset, ID, prediction string and completion status (`ok` or `empty`). Use one file per system. Supply only review files whose records belong to your prepared board. The datasets and review files can include your own. [Reference and prediction format](../README.md) · [Public source loaders](../sources/README.md)

```sh
python listening_review.py compare board.json a=a.jsonl b=b.jsonl --reviews listening/primock57.json listening/fareez-osce.json listening/multimed-en.json
python listening_review.py queue board.json a=a.jsonl b=b.jsonl > blinded-queue.jsonl
```

Each decision points to the recording, original reference digest and exact half-open character offsets. Audio intervals in seconds are provided when the historical review recorded them. A replacement changes only the quoted occurrence. For example, a particular “Implanon” becomes “implant”. Other uses in the consultation retain their own meaning. A confirmed reference stays. An uncertain identity is excluded for every system. A majority transcript alone cannot establish what was audible. The CLI checks source revisions, text hashes and span contents and reports its own fingerprints.

Read `wrong_or_missing / reference` as incorrect or dropped named-drug mentions divided by eligible reference mentions. Read `extra` separately. Excluded identities have their own count. For extra words in an uncertainty span the tool suppresses the directly aligned candidate when its location can be mapped one to one. Other additions follow the ordinary alignment. Whole-record WER, doses and other original-reference measures remain available from `reference_board.py`. This edition only supplies reviewed counts for clinical and named-drug mentions.

## Review every participating system fairly

Build the queue on the original references with predictions from every system in the table. It takes the union of drug and dose discrepancies, including additions, bound-dose changes, possible drug candidates and edited publisher targets. For an insertion or ambiguous alignment the reviewer gets the full recording ID. The output lists reference locations without system names, transcripts, votes or the effect on ranking. Include independently reported disagreements that automated tagging missed.

For each flagged passage, apply existing audio evidence or have an independent reviewer judge the original recording without seeing system preferences. Record a confirmed source, a precise correction or an exclusion for an unresolved identity. Preserve audible dose information when only the drug identity is uncertain. Publish the resolved public decisions, eligible and excluded counts, and review coverage for the full participating roster before promoting a reviewed result to the headline. A new system may add cases to that queue. Freeze each new edition and rescore all systems from saved predictions.
