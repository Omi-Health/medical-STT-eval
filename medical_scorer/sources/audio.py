"""Fetch publisher audio by recording ID and reproduce the benchmark's submitted WAV."""
import argparse
from functools import lru_cache
import gzip
import hashlib
import io
import shutil
import sys
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import urllib.request
import wave
import zipfile

from tasks import task_for

CATALOG = Path(__file__).with_name("audio_sources.jsonl.gz")
FAREEZ_FILE = "https://ndownloader.figshare.com/files/30598530"
FAREEZ_MD5 = "9c79f2050dbdaf13fb1c2c5d38587d60"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def catalog():
    with gzip.open(CATALOG, "rt", encoding="utf-8") as source:
        return {row["id"]: row for row in map(json.loads, source)}


@lru_cache(maxsize=2)
def parquet(repo, revision, shard):
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    handle = HfFileSystem().open(f"datasets/{repo}@{revision}/{shard}", "rb", block_size=1 << 20)
    return pq.ParquetFile(handle)


@lru_cache(maxsize=1)
def audio_group(repo, revision, shard, group):
    return parquet(repo, revision, shard).read_row_group(group, columns=["audio"])["audio"]


def hf_audio(row):
    args = row["repo"], row["revision"], row["shard"]
    file = parquet(*args)
    offset = row["row"]
    for group in range(file.num_row_groups):
        length = file.metadata.row_group(group).num_rows
        if offset < length:
            item = audio_group(*args, group)[offset].as_py()
            return item if isinstance(item, bytes) else item["bytes"]
        offset -= length
    raise ValueError(f"out-of-range row for {row['id']}")


def fareez_zip(destination):
    """Check the publisher's complete ZIP once, then read exactly one named member per turn."""
    destination = Path(destination)
    check = hashlib.md5()
    with urllib.request.urlopen(FAREEZ_FILE, timeout=90) as source, tempfile.NamedTemporaryFile(
        dir=destination.parent, delete=False
    ) as out:
        temporary = Path(out.name)
        try:
            while block := source.read(1 << 20):
                out.write(block)
                check.update(block)
            if check.hexdigest() != FAREEZ_MD5:
                raise ValueError("Fareez publisher ZIP checksum mismatch")
            out.flush()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def source_bytes(row, fareez_archive=None, source_root=None):
    if source_root and "path" in row:
        return (source_root / row["path"]).read_bytes()
    if row["dataset"] == "fareez-osce" and fareez_archive:
        with zipfile.ZipFile(fareez_archive) as archive:
            paths = [p for p in archive.namelist() if p.endswith("/" + row["path"])
                     and not p.startswith("__MACOSX")]
            if len(paths) != 1:
                raise ValueError(f"expected one Fareez recording for {row['id']}")
            return archive.read(paths[0])
    return hf_audio(row)


def riff_chunk(kind, data):
    return kind + struct.pack("<I", len(data)) + data + (b"\0" if len(data) % 2 else b"")


PINNED_FFMPEG = "jrottenberg/ffmpeg@sha256:54a2efdaa90e265ff635a35d4cc87c1cdeebc2e28172b14d2fa3f175b23e3951"


def resolve_decoder(decoder):
    """auto uses the pinned Docker image when Docker is installed, otherwise the local FFmpeg."""
    if decoder != "auto":
        return decoder
    return "pinned" if shutil.which("docker") else "local"


_warned = False


def reusable(destination, row, decoder):
    """Reuse a verified WAV. A locally decoded file is reused only by the local decoder."""
    destination = Path(destination)
    if not destination.exists():
        return False
    actual = sha256(destination.read_bytes())
    if actual == row["wire_sha256"]:
        return True
    marker = destination.with_name(destination.name + ".local")
    if resolve_decoder(decoder) != "local" or not marker.exists():
        return False
    try:
        saved = json.loads(marker.read_text())
    except ValueError:
        return False
    return saved == {"source_sha256": row["source_sha256"], "wav_sha256": actual}


def wire_wav(source, row, decoder="pinned"):
    global _warned
    decoder = resolve_decoder(decoder)
    if sha256(source) != row["source_sha256"]:
        raise ValueError(f"publisher audio checksum mismatch for {row['id']}")
    if row["dataset"] == "primock57":
        with wave.open(io.BytesIO(source), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                raise ValueError("unexpected mixed WAV format")
            pcm = wav.readframes(wav.getnframes())
    else:
        # Some codecs use seek information (including MP3 gapless tags) only on regular files.
        with tempfile.NamedTemporaryFile() as fh:
            fh.write(source)
            fh.flush()
            program = ["ffmpeg"]
            input_file = fh.name
            if decoder == "pinned":
                program = ["docker", "run", "--rm", "--platform", "linux/amd64", "--network", "none",
                           "-v", f"{fh.name}:/input:ro", PINNED_FFMPEG]
                input_file = "/input"
            pcm = subprocess.check_output([*program, "-v", "error", "-nostdin", "-i", input_file,
                                           "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"])
    fmt = riff_chunk(b"fmt ", struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16))
    info = b""
    if row["encoder_tag"]:
        info = riff_chunk(b"LIST", b"INFO" + riff_chunk(b"ISFT", row["encoder_tag"].encode() + b"\0"))
    wav = riff_chunk(b"RIFF", b"WAVE" + fmt + info + riff_chunk(b"data", pcm))
    if sha256(wav) != row["wire_sha256"]:
        if decoder == "pinned" or row["dataset"] == "primock57":
            raise ValueError(f"wire SHA-256 mismatch for {row['id']}. Check the FFmpeg decoder version.")
        if not _warned:
            print("Note: your local FFmpeg decodes some files with tiny differences from the published audio. "
                  "The recordings are the same. Use --decoder pinned with Docker for byte-identical files.",
                  file=sys.stderr)
            _warned = True
    return wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    catalog_command = commands.add_parser("manifest")
    catalog_command.add_argument("--dataset")
    fetch = commands.add_parser("fetch")
    fetch.add_argument("id")
    fetch.add_argument("out", type=Path)
    group = commands.add_parser("fetch-set", help="materialize one dataset; reuse verified local WAVs")
    group.add_argument("dataset")
    group.add_argument("folder", type=Path)
    group.add_argument("--limit", type=int, help="use the first N rows in the published order")
    for command in (group, fetch):
        command.add_argument("--decoder", choices=("auto", "local", "pinned"), default="auto",
                             help="auto uses Docker when installed, otherwise the local FFmpeg")
        command.add_argument("--fareez-zip", type=Path)
        command.add_argument("--source-root", type=Path, help="existing PriMock checkout or extracted Fareez Data folder")
    download = commands.add_parser("fareez-zip")
    download.add_argument("out", type=Path, help="one-time download, 1.03 GB")
    args = parser.parse_args()
    if args.action == "fareez-zip":
        fareez_zip(args.out)
        return
    rows = catalog()
    if args.action == "manifest":
        for row in rows.values():
            if not args.dataset or row["dataset"] == args.dataset:
                print(json.dumps({**row, **task_for(row)}, ensure_ascii=False))
    else:
        if args.action == "fetch":
            if args.id not in rows:
                parser.error("unknown recording ID")
            jobs = [(rows[args.id], args.out)]
        else:
            selected = [r for r in rows.values() if r["dataset"] == args.dataset]
            if not selected or (args.limit is not None and args.limit < 1):
                parser.error("use an existing dataset name and a positive limit")
            jobs = [(r, args.folder / (r["id"] + ".wav")) for r in selected[:args.limit]]
        for row, destination in jobs:
            marker = destination.with_name(destination.name + ".local")
            if not reusable(destination, row, args.decoder):
                wav = wire_wav(source_bytes(row, args.fareez_zip, args.source_root), row, args.decoder)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
                    tmp = Path(out.name)
                    try:
                        out.write(wav)
                        out.flush()
                        tmp.replace(destination)
                    finally:
                        tmp.unlink(missing_ok=True)
                if sha256(wav) != row["wire_sha256"]:
                    marker.write_text(json.dumps({"source_sha256": row["source_sha256"], "wav_sha256": sha256(wav)}))
                else:
                    marker.unlink(missing_ok=True)
            print(json.dumps({"id": row["id"], "dataset": row["dataset"], **task_for(row),
                              "wire_sha256": sha256(destination.read_bytes()),
                              "audio": str(destination.resolve())}), flush=True)


if __name__ == "__main__":
    main()
