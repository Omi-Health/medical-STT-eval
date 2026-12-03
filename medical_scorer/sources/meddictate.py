"""Prepare the English Med-Dictate formatted-note evaluation reference, text columns only."""
import hashlib
import json
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

REPO = "corti/med-dictate"
REVISION = "2a840558d221b4f306c52419d58f93270ea599bb"


def manifest():
    with HfFileSystem().open(f"datasets/{REPO}@{REVISION}/en/test-00000-of-00001.parquet",
                             "rb", block_size=65536) as source:
        table = pq.ParquetFile(source).read(columns=["id", "transcription_formatted", "transcription", "medical_terms",
                                                    "medical_terms_formatted", "formatting_terms"])
    records = table.to_pylist()
    if len(records) != 24 or len({r["id"] for r in records}) != 24:
        raise ValueError("Unexpected English Med-Dictate split")
    for i, row in enumerate(records):
        ref = row["transcription_formatted"]
        yield {"id": "med-dictate/" + row["id"], "dataset": "med-dictate-en-formatted",
               "language": "en", "reference": ref, "reference_sha256": hashlib.sha256(ref.encode()).hexdigest(),
               "source_repo": REPO, "parquet": "en/test-00000-of-00001.parquet", "row": i,
               "reference_spoken": row["transcription"], "target_terms_spoken": row["medical_terms"],
               "source_revision": REVISION, "target_terms": row["medical_terms_formatted"],
               "formatting_terms": row["formatting_terms"]}


if __name__ == "__main__":
    for item in manifest():
        print(json.dumps(item, ensure_ascii=False, sort_keys=True))
