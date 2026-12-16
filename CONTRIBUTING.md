# Contributing

For a new dataset, identify the source, licence, pinned revision, reconstruction steps and audio checksums. Include a stable dataset/recording ID pair, English reference and scenario per row. Identify whether a publisher provides spoken text, formatted notes, or both. Add a small redistributable example and a self-score test. Keep private audio, text and credentials on your machine. [Source loaders](medical_scorer/sources/)

For a vendor recipe, state the exact model and API transport, link the provider documentation, and include a synthetic request and response fixture. Check the model returned by the API when supplied. Cache by the audio actually sent and the wire-affecting settings. A failure and a completed empty transcript need distinct dispositions. [Adapters](benchmark_adapters/)

For model results, report the board and scorer fingerprints, configuration, capture dates, per-corpus coverage and clinical counts. Note any known training overlap. Use the same recordings for every model in a comparison. [How the leaderboards work](METHODOLOGY.md#how-the-leaderboards-work)

Run the scorer test suite and the quickstart before opening a PR. Describe any change to denominators, accepted references or existing model output. [Methodology](METHODOLOGY.md)
