# Medical ASR benchmark methodology

## How the leaderboards work

[Batch and realtime](README.md#batch) pool PriMock57, Fareez OSCE, Eka and MultiMed. [Dictation](README.md#dictation) pools formatted batch output on MED-Term and Med-Dictate. Each model contributes one run per dataset. For each metric we divide total errors by the total number of reference items, then rank by unrounded word error rate. Equal rates share a rank.

The [dataset tables](docs/results/README.md#scoring) use the original references and include all Eka categories. For a run that attempted the full dataset, we score failed requests as empty transcripts. We include returned text flagged for review. Stopped runs show coverage only.

## Choose the task before running models

The four main datasets use each model’s standard settings. The two dictation datasets also test formatting. Report the dataset, transport, requested/returned model and settings, scorer and reference hashes, and broken or missing requests. For streaming, score committed finals. A batch submission and a paced realtime submission are different conditions.

| Scenario | Dataset or evidence | Requested output |
|---|---|---|
| Conversation | PriMock57 and Fareez OSCE. Eka’s 110 rows marked `conversation`. | Standard transcript. |
| Read speech and isolated terms | Eka’s 1,303 `narration_sentence` and 2,206 `narration_entity` clips. | Standard transcript. Keep the category labels for separate analysis. |
| Mixed clinical speech | 4,751 MultiMed English test clips from varied source contexts. | Standard unless the source supplies a finer label for the recording. |
| Natural dictation | A clinician dictates a note without spoken layout commands. A custom dataset can label these rows `natural_dictation`. | Start with the standard transcript. Run a fixed neutral dictation instruction as a separately named experiment if the provider supports it. |
| Command dictation | Corti MED-Term English and Med-Dictate English have two publisher references for each clip. | Score literal command words against the spoken reference and rendered punctuation/layout against the formatted one. Include the unchanged standard capture as a paired baseline against each reference. |

`medical_scorer/sources/tasks.py` retains a recording-level `scenario` override. A reference row can supply `reference_form`, alternate `reference_spoken` or `reference_formatted`, and reference-specific term annotations. Declare those metadata before inspecting vendor transcripts. A spoken-only reference cannot test formatted-note accuracy. When switching reference forms, regenerate the board so positions and targets refer to the chosen text. On both Corti sets, retain the original dataset, speaker, publisher terms and licence. [Public sources and restrictions](medical_scorer/sources/README.md)

For the [realtime dictation tables](docs/results/README.md#med-term-realtime), each provider streams each dictation once at speaking speed. Where the provider documents a realtime formatting option for the same model, we request it: Omi with `dictation: formatted` and Deepgram with `dictation=true`. The other providers return their standard final transcript. We score the final transcript against the written reference. Live captions and latency are not part of this comparison.

## Scoring and eligibility

Report scores for each corpus alongside pooled WER. Count named-drug substitutions and deletions, added drugs, missed doses, dose-to-drug binding errors, and negation. Include the denominator. The deterministic scorer's lexicon has finite coverage. Independently annotated drug spans provide a second, explicitly labelled retention metric, including for new medications. A reference agrees with itself at zero errors. Validate short examples including a wrong unit, flipped yes/no, and drug swap before using a new reference edition.

Run `python medical_scorer/coverage_report.py BOARD.json MODEL=predictions.jsonl` for the coverage table, or pass `--json` for per-corpus counts, the scored-subset fingerprint and source-annotated metrics. Success with an empty transcript scores as deletions. Failed or missing captures appear separately and have diagnostics only on completed recordings. The local comparison tool requires complete prediction files before ranking. Declare membership independently of which model completed a recording.

Use original references for the main result. Apply source-anchored listening corrections to every vendor and publish original and reviewed results separately. Select disputes across the full board with vendor identity hidden. [Listening review](medical_scorer/listening/)

## Optional reference-only medication proposals

[Step by step guide to selecting terms, reviewing suggestions and scoring approved quotes](docs/reference-judge.md)

A reviewer may extend the target annotations for a dataset. From `medical_scorer/`, run the following against your chosen OpenAI-compatible chat server. The input is the reference text alone. Supply a local endpoint for confidential data. An HTTP bearer key can be read from `SPAN_API_KEY`.

```sh
python propose_spans.py propose refs.jsonl receipts --base-url http://127.0.0.1:8000/v1 --model YOUR_MODEL
python propose_spans.py check refs.jsonl receipts > candidates.jsonl
```

The checker anchors quotes to unique positions on the frozen reference, rejects partial numeric tokens, and retains ambiguous, unsupported and malformed results for inspection. A model can miss facts. Independently review accepted targets, add a human `origin`, keep a decision log and prepare a new board with `--annotations`. The leaderboard reads the accepted annotations offline. Each local receipt contains the raw model response, requested model, endpoint and prompt fingerprint. Keep each run in its own directory. [Annotation format and review process](medical_scorer/README.md)

The coverage JSON reports each reviewed category under `annotated_spans_by_category`. A reference-anchored medication outside the fixed vocabulary counts there. Its denominator is the number of accepted occurrences in scored recordings. Report this measure separately from the versioned vocabulary-based drug error rate.
