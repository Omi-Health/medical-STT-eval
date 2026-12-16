# Review the medical terms

[Step 2 of the benchmark](run-your-own.md#start-with-audio) already finds medical terms, drug names and doses locally. You can add extra checks if your dataset contains a new medication or a phrase you want to track.

Use the [optional LLM review](#use-an-optional-judge) to find candidates across many transcripts, or mark specific phrases yourself. The scorer reports approved phrases separately from the standard word, medical term, drug and dose error rates.

## Choose terms yourself

For a short list, add `target_terms` to each row of `runs/clinic/refs.jsonl`.

```json
{"dataset":"clinic","id":"1","language":"en","audio":"visit-1.wav","reference":"She takes metformin 500 mg twice daily.","target_terms":["metformin","500 mg","twice daily"]}
```

Use phrases that appear once in the recording. Include these labels before preparing `board.json` in [step 2](run-your-own.md#start-with-audio). The saved board includes them automatically. The scorer checks the words in order, ignoring case and most punctuation. “500 mg” and “five hundred milligrams” can count as different wording even when the dose is equivalent.

For repeated phrases or your own categories, use `targets` instead of `target_terms`. Mark each occurrence with its exact quote and character positions, counting from zero and stopping just after the last character.

```json
{"dataset":"clinic","id":"1","language":"en","audio":"visit-1.wav","reference":"She takes metformin 500 mg twice daily.","targets":[{"category":"drug","text":"metformin","start":10,"end":19}]}
```

## Use an optional judge

Run this after preparing your [reference transcripts and medical terms](run-your-own.md#start-with-audio) and before transcribing the audio. The [judge script](../medical_scorer/propose_spans.py) looks for medication names, doses and frequencies in the reference text. It can suggest terms the rules already found. Use the reference and the scorer’s findings to decide which extras to keep. The judge never sees the audio or model outputs.

**1. Choose a model.** Complete the [setup](run-your-own.md#set-up), then fill in the judge settings in `.env`. See the [example settings](../.env.example).

| Setting | What to enter |
| --- | --- |
| `SPAN_BASE_URL` | Your OpenAI-compatible endpoint including `/v1`, for example `http://127.0.0.1:8000/v1` for a local server |
| `SPAN_MODEL` | The model name your endpoint accepts |
| `SPAN_API_KEY` | The key for that endpoint, if required |

**2. Find candidate terms.** The first command sends the reference text to the endpoint you chose and may incur charges. Use an endpoint approved for that data. The second command checks each quote against your original text locally.

```sh
python3.12 medical_scorer/propose_spans.py propose runs/clinic-batch/refs.jsonl runs/judge --env-file .env
python3.12 medical_scorer/propose_spans.py check runs/clinic-batch/refs.jsonl runs/judge > runs/candidates.jsonl
```

**3. Review the suggestions.** You’ll see the drug names the scorer found in each recording alongside the LLM’s suggestions. Check that each dose and frequency belongs to the right drug. Type `y` to accept a group or press Enter to skip it. The script skips missing or ambiguous quotes automatically. You can inspect those in `runs/candidates.jsonl`. Check for terms the judge missed, too.

```sh
python3.12 medical_scorer/propose_spans.py review runs/clinic-batch/refs.jsonl runs/judge \
  --reviewer reviewer-1 --out runs/approved.jsonl
```

**4. Add the terms you approved.** If you accepted any suggestions, rebuild the step 2 board from the original references and the approved file. If you skipped every suggestion, keep the original board and go straight to step 3.

```sh
python3.12 medical_scorer/reference_board.py prepare runs/clinic-batch/refs.jsonl \
  --annotations runs/approved.jsonl --out runs/clinic-batch/board.json
python3.12 medical_scorer/reference_board.py audit runs/clinic-batch/board.json
```

[Continue to step 3](run-your-own.md#3-transcribe-the-audio). Every model will use the same approved terms. If you have the transcripts already, [run step 4 offline](run-your-own.md#4-compare-the-results).

Keep the approved file with the references you reviewed. The scorer rejects approvals if the text changes. Use a fresh judge folder and output file for a new review.

[Inspect reference facts](../medical_scorer/README.md#review-the-facts-before-inference) · [Matching rules](../medical_scorer/targets.py) · [Scoring method](../METHODOLOGY.md)
