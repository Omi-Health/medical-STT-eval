"""Build an English reference manifest from original public sources."""

import argparse
import hashlib
import json
import re
from pathlib import Path

PRI = "c0e6c11528ec150f5ff98627f8e86c2d6e731c33"
FAREEZ = "10.6084/m9.figshare.16550013.v1"
HUB = {
    "med-term": (
        "corti/med-term",
        "478865727c56f3b17ce20ee6c5e11f84f16676be",
        ["en/test-00000-of-00001.parquet"],
    ),
    "eka": (
        "ekacare/eka-medical-asr-evaluation-dataset",
        "433e66037c8aebb8f396b938624a5ab6afc4ca36",
        [f"en/test-{i:05d}.parquet" for i in range(8)],
    ),
}


def primock(repo):
    from audio import catalog
    import urllib.request
    for item in catalog().values():
        if item["dataset"] != "primock57":
            continue
        session = item["id"].split("/")[1]
        file = f"data/cleaned_transcripts/{session}_pure_text.txt"
        if not (repo / file).exists():
            # ZIP and shallow clones need no old Git objects.
            url = f"https://raw.githubusercontent.com/Omi-Health/medical-STT-eval/{PRI}/{file}"
            with urllib.request.urlopen(url, timeout=60) as response:
                text = response.read().decode().strip()
        else:
            text = (repo / file).read_text().strip()
        if hashlib.sha256(text.encode()).hexdigest() != item["reference_sha256"]:
            raise ValueError(f"reference differs from the pinned PriMock edition for {session}")
        yield dict(id=item["id"], dataset="primock57", session=session, reference=text,
                   source_revision=PRI, audio_path=item["path"], historical_55=item["historical_55"])


def fareez(root):
    transcripts = sorted((p for p in (root / "Clean Transcripts").iterdir() if p.name.endswith(".txt")), key=lambda p: p.name)
    for file in transcripts:
        session = file.stem
        audio = Path("Audio Recordings") / (session + ".mp3")
        if not (root / audio.as_posix()).is_file():
            raise ValueError(f"Missing original recording for {session}")
        raw = file.read_bytes()
        encoding = (
            "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        )
        original = raw.decode(encoding)
        if "\x00" in original:
            raise ValueError(f"Unexpected transcript encoding for {session}")
        pieces = re.split(r"(?im)^\s*([dp])\s*:\s*", original)
        words = pieces[0].split()
        roles = []
        for speaker, passage in zip(pieces[1::2], pieces[2::2]):
            start = len(words)
            words.extend(passage.split())
            roles.append(dict(role=speaker.upper(), start_word=start, end_word=len(words)))
        yield dict(
            id="fareez/" + session,
            dataset="fareez-osce",
            session=session,
            has_role_markers=bool(roles),
            turns=roles,
            reference=" ".join(words),
            audio_path=audio.as_posix(),
            source_revision=FAREEZ,
        )


def hub_rows(name):
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    fs = HfFileSystem()
    repo, revision, shards = HUB[name]
    columns = (
        [
            "speaker_id",
            "transcription_formatted",
            "transcription",
            "formatting_terms",
            "medical_terms_formatted",
            "medical_terms",
        ]
        if name == "med-term"
        else [
            "text",
            "md5_audio",
            "speaker",
            "session_id",
            "recording_context",
            "medical_entities",
        ]
    )
    for shard in shards:
        with fs.open(
            f"datasets/{repo}@{revision}/{shard}", "rb", block_size=65536
        ) as handle:
            # Column projection keeps audio on the Hub.
            rows = pq.ParquetFile(handle).read(columns=columns).to_pylist()
        for index, row in enumerate(rows):
            item = dict(
                id=f"{name}/{Path(shard).stem}/{index}",
                dataset=name + "-en",
                source_revision=revision,
                source_repo=repo,
                parquet=shard,
                row=index,
            )
            if name == "med-term":
                item.update(
                    reference=row["transcription_formatted"],
                    speaker=row["speaker_id"],
                    reference_spoken=row["transcription"],
                    target_terms_spoken=row["medical_terms"],
                    formatting_terms=row["formatting_terms"],
                    target_terms=row["medical_terms_formatted"],
                )
            else:
                item.update(
                    reference=row["text"],
                    speaker=row["speaker"],
                    session=row["session_id"],
                    recording_context=row["recording_context"],
                    md5_audio=row["md5_audio"],
                    source_entities=row["medical_entities"],
                    branded_drug_context=True,
                )
            yield item


def manifest(args):
    if args.dataset == "primock":
        rows = list(primock(args.root))
    elif args.dataset == "fareez":
        if args.root:
            rows = list(fareez(args.root))
        else:
            import zipfile
            import fsspec
            from audio import FAREEZ_FILE
            with fsspec.open(FAREEZ_FILE, "rb", block_size=262144) as fh, zipfile.ZipFile(fh) as archive:
                rows = list(fareez(zipfile.Path(archive, "Data/")))
    else:
        rows = list(hub_rows(args.dataset))
    expected = {"primock": 57, "fareez": 272, "med-term": 200, "eka": 3619}[
        args.dataset
    ]
    if len(rows) != expected or len({row["id"] for row in rows}) != expected:
        raise ValueError(
            f"Expected {expected} distinct {args.dataset} rows, received {len(rows)}"
        )
    for row in rows:
        if not (isinstance(row["reference"], str) and row["reference"].strip()):
            raise ValueError(f"Missing reference for {row['id']}")
        row["language"] = "en"
        row["reference_sha256"] = hashlib.sha256(row["reference"].encode()).hexdigest()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["primock", "fareez", "eka", "med-term"])
    parser.add_argument(
        "--root",
        type=Path,
        help="public Git checkout for PriMock or extracted original Fareez Data directory",
    )
    args = parser.parse_args()
    if args.dataset == "primock" and args.root is None:
        args.root = Path(__file__).resolve().parents[2]
    for record in manifest(args):
        print(json.dumps(record, ensure_ascii=False, sort_keys=True))
