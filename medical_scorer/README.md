# Medical ASR reference scorer for English

[Run your own benchmark from the repository root](../docs/run-your-own.md) · [Review clinical terms with an optional judge](../docs/reference-judge.md)

Prepare clinical facts from reference transcripts once. Inspect them, freeze the board and score every recognizer against the same file. Everything below runs locally. You can combine published corpora with confidential recordings and keep the resulting board on your own machine.

## Try a two-dataset leaderboard

From this directory, using CPython 3.12:

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover
.venv/bin/python reference_board.py prepare examples/references.jsonl examples/my-references.jsonl --out board.json
.venv/bin/python reference_board.py audit board.json
.venv/bin/python reference_board.py inspect board.json my-clinic visit-1
.venv/bin/python reference_board.py score board.json examples/combined-predictions.jsonl --explain
.venv/bin/python reference_board.py leaderboard board.json demo=examples/combined-predictions.jsonl identity=examples/combined-identity.jsonl
```

Both example datasets have a recording called `visit-1`. Each prediction is joined on **dataset and recording ID**. The five-row identity control should have zero word and clinical errors. The example recognizer changes the insulin dose; the explanation shows the missing drug/value/unit tuple and the proposed extra tuple.

## Bring your own dataset

Write one JSON object per line for each recording. Keep its ID, reference text, language and dataset label fixed. Supply a source revision when available. The baseline accepts English. Empty reference text is permitted for a designated silence control.

```json
{"dataset":"my-clinic","id":"d17","language":"en","reference":"No chest pain.","source_revision":"2026-12-02","targets":[{"start":3,"end":13,"text":"chest pain","category":"symptom","origin":"blinded review"}]}
```

Store one completed prediction per row, for each recognizer. An explicit success status and a string transcript are required.

```json
{"dataset":"my-clinic","id":"d17","status":"ok","prediction":"Chest pain."}
```

Prepare all desired reference files together. Supply each system's predictions across that same set to the leaderboard command. It reports each dataset and pooled counts, plus a simple ordering by pooled word error rate. Pooled WER weights words, so publish the component corpora alongside it. A genuine empty transcript counts as deletions. A failed request, duplicate, missing row or unexpected recording makes the model ineligible for a complete comparison.

## Review the facts before inference

- **Clinical vocabulary and named medicines.** The compiled row contains the normalized token sequence and each scored occurrence's key and zero-based token position in that sequence. These positions refer to normalized tokens. Source-provided spans and numeric quantities separately include original-text character offsets. The term and drug vocabularies and their provenance are inspectable in this directory. Some ambiguous ordinary words require nearby clinical context.
- **Numbers and doses.** Quantity facts contain the original span, numeric values, unit, comparator/range, possible drug anchor and any uncertainty. Count medication quantities, missing number/unit pairs and misses bound to a named drug separately. A numeric `U` directly following a drug and dose can mean units. `2x daily` can mean twice daily. `U-100`, an isolated `x`, or an unsupported compound does not establish a dose. The binding metric uses a local window and stops at another recognized medication. Its limited vocabulary and attachment rules can miss real medicines or misassign instructions.
- **Independent targets.** Supply human- or publisher-labelled occurrences in `targets` with half-open Unicode character offsets and exact quoted text. Each target gets a verbatim-retention decision and a category subtotal. Native Eka annotations supply positions. For Corti phrase lists the importer counts a single token-aligned occurrence, retaining repeated or missing phrases as explicit exclusions. A source annotation can find a brand absent from the lexicon. A verbatim target can also mark a harmless spelling or formatting difference.
- **Review process.** Sample randomly within each source and inspect difficult cases separately. Review the original audio if the written reference is uncertain. A reviewer can add independent target spans or correct a reference, documenting source, intent and rationale before viewing model identities. Rebuild for every provider under a new board hash. For a shared vocabulary or unit policy change, update code, vocabulary provenance and synthetic positive/negative fixtures, then replay both boards. A local target extension affects the separate target metric. This keeps the base clinical definition comparable.
- **Optional machine suggestions.** A model can propose missing spans to a reviewer from an authorized reference alone. Save its exact quoted span, model/version and prompt, then retain accepted and rejected decisions. Only approved annotations enter the versioned inputs. Replicators score those frozen inputs offline. The standard has no LLM dependency and does not give a model access to private transcripts.

## Add a reviewed annotation without editing a source dataset

Run `python reference_board.py review-queue board.json > candidates.jsonl` to surface ambiguous source phrases, source-labelled drug spans where the reviewed dictionary finds no drug in the phrase, and uncertain numeric quantities. These flags are leads for a reviewer. Add a random reference sample to look for omissions the rules never flag. Review against gold text or permitted audio, with model outputs hidden.

For accepted additions, create one JSONL review row per recording. Copy its `dataset`, `id` and `reference_sha256` from `inspect`. Supply a `targets` array with each accepted span’s `start`, `end`, exact `text`, `category` and `origin` (review panel or source). Use `python reference_board.py prepare original.jsonl --annotations approved.jsonl --out reviewed.json`. Original source labels remain available. Published counts distinguish uncertainties, literal clinical-target edits and the core scorer’s named-drug/dose decisions. A wrong reference digest or duplicate occurrence fails the build. Do not commit locally generated review queues containing private text.

## Read the result

Report paired counts against the same reference and scorer hashes. Word error rate is substitutions, deletions and insertions divided by reference words. Clinical edits use the corresponding clinical-token counts. For named drugs, show **wrong plus dropped** and show **added** separately. Dose misses, medication quantities wrong or missing, bound-dose misses, frequency and negation are distinct diagnostics with their own denominators. A zero denominator yields an undefined rate. These panels overlap and should not be added together. Rule-based assertion checks cover a limited set of constructions. Clinical harm requires independent assessment.

The prepared board contains the full transcript, reference facts and any supplied targets. Keep private boards, prediction files and detailed explanations local. You can share the software, agreed input digest and suitable aggregates independently. Reference hashes attest to content identity. They do not certify the medical completeness or correctness of a human transcript.

Profile `omi-medical-asr-en-reference-v1` extends RC2. It adds manifest preparation, auditable drug-bound decisions, contextual U and frequency shorthand, and a boundary between two named drugs when attaching a dose. Its scores carry a new fingerprint. Run every system under the same version. [Vocabulary sources and licences](PROVENANCE.md)

Use the supplementary listening edition to replay exact reference corrections, exclude uncertain identities and build a blind queue from all participants. [Listening decisions and commands](listening/README.md)

To show a partially complete system, run `python coverage_report.py board.json recognizer=predictions.jsonl`. The table shows coverage, missing and failed recordings, WER, named-drug errors and missed doses. Only complete results rank. [Reference scenarios and optional span proposals](../METHODOLOGY.md)
