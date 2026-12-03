# Contributing

For a new dataset, identify the source, licence, pinned revision, reconstruction steps and audio checksums. Include a stable dataset/recording ID pair, English reference and scenario per row. Identify whether a publisher provides spoken text, formatted notes, or both. Add a small redistributable example and a self-score test. Keep private audio, text and credentials on your machine. [Source loaders](medical_scorer/sources/)

For a vendor recipe, state the exact model and API transport, link the provider documentation, and include a synthetic request and response fixture. Check the model returned by the API when supplied. Cache by the audio actually sent and the wire-affecting settings. A failure and a completed empty transcript need distinct dispositions. [Adapters](benchmark_adapters/)

For model results, report the board and scorer fingerprints, configuration, capture dates, per-corpus coverage and clinical counts. Historical PriMock-only results can still target the April 55-session table. [Lanson S2](https://github.com/Omi-Health/medical-STT-eval/pull/5), [Oruk Fourier](https://github.com/Omi-Health/medical-STT-eval/pull/6) and [Yoob](https://github.com/Omi-Health/medical-STT-eval/pull/7) can keep their April results; authors may separately submit those saved transcripts against the frozen 55-session membership or add the missing captures for a full edition. An optional port preserves the original comparison and author credit.

Run the scorer test suite and the quickstart before opening a PR. Describe any change to denominators, accepted references or existing model output. [Methodology](METHODOLOGY.md)
