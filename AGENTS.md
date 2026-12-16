# Agent guide

Open Medical ASR Benchmark: public English medical speech datasets, provider adapters and an offline medical scorer.

## Layout

- `medical_scorer/`: reference boards, word and medical error rates, drug and dose scoring, optional LLM term review (`propose_spans.py`) and dataset loaders in `sources/`.
- `benchmark_adapters/`: one recipe and provider module per speech API. `run.py` prepares a dataset, captures providers and scores them.
- `docs/results/`: aggregate counts in `scores.csv`. `render.py` rebuilds every table in `README.md` and `docs/results/README.md`.
- `docs/run-your-own.md` and `docs/reference-judge.md`: user guides.

## Commands

```sh
python3.12 -m pip install -r medical_scorer/requirements.txt -r benchmark_adapters/requirements.txt
python3.12 -m unittest discover -s medical_scorer
python3.12 -m pytest benchmark_adapters/tests
python3.12 docs/results/render.py --check
python3.12 medical_scorer/leaderboard.py
```

## Rules

- Never commit `.env`, `runs/`, receipts, audio or transcripts of private recordings.
- Edit `docs/results/scores.csv`, then run `render.py`. Do not edit the generated tables by hand.
- A provider change needs a recipe update, a synthetic request and response fixture and passing tests.
- Use the same recordings, references and scorer version for every model in a comparison.
