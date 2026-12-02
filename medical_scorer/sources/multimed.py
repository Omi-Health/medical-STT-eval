"""Build the MultiMed English test scorecard inputs without reading audio bytes."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

REPO = "leduckhai/MultiMed"
REVISION = "459d0ab6db332904f9d7b76a8baabf3333958fa8"


def manifest(audit=None):
    # Only the model owner can characterize its training exposure.
    known = None
    if audit is not None:
        if not isinstance(audit, list) or not all(isinstance(i, str) for i in audit):
            raise ValueError("Exposure audit must list stable row IDs")
        known = set(audit)
    seen = set()
    fs = HfFileSystem()
    for n in range(2):
        shard = f"test-{n:05d}-of-00002"
        path = f"English/{shard}.parquet"
        with fs.open(f"datasets/{REPO}@{REVISION}/{path}", "rb", block_size=65536) as f:
            data = pq.ParquetFile(f).read(columns=["audio.path", "text", "duration"])
        for i, row in enumerate(data.to_pylist()):
            source_id = f"{shard}/{row['audio']['path']}"
            row_id = f"multimed/{shard}/{i}"
            if row_id in seen or not row["text"].strip() or row["duration"] <= 0:
                raise ValueError(f"Invalid source row {path} {i}")
            seen.add(row_id)
            exposure = "undisclosed"
            if known is not None:
                exposure = (
                    "prior_training_text_match"
                    if row_id in known
                    else "no_match_in_supplied_text_audit"
                )
            yield dict(
                id=row_id,
                dataset="multimed-en",
                language="en",
                source_repo=REPO,
                source_revision=REVISION,
                parquet=path,
                row=i,
                source_id=source_id,
                duration_s=row["duration"],
                reference=row["text"],
                reference_sha256=hashlib.sha256(row["text"].encode()).hexdigest(),
                clip_exposure=exposure,
                talk_speaker_exposure="unknown",
            )
    if len(seen) != 4751 or (known is not None and known - seen):
        raise ValueError("Incomplete split or exposure audit from another revision")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--training-audit", type=Path, help="model-specific private text-match audit"
    )
    args = cli.parse_args()
    audit = (
        json.loads(args.training_audit.read_bytes()) if args.training_audit else None
    )
    # Validate the complete set before emitting rows.
    for item in list(manifest(audit)):
        print(json.dumps(item, sort_keys=True, ensure_ascii=False))
