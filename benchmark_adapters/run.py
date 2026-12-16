"""Prepare one English dataset, capture the selected providers and score the same recordings."""
import argparse
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import wave

from .__main__ import main as capture_main
from .core import VENDORS, atomic, canonical, recipe
from .settings import load_settings

SCORER = Path(__file__).resolve().parents[1] / "medical_scorer"
sys.path.insert(0, str(SCORER))
import leaderboard
import reference_board as rb

DATASETS = {
    "primock": "primock57", "fareez": "fareez-osce", "eka": "eka-en",
    "multimed": "multimed-en", "med-term": "med-term-en",
    "med-dictate": "med-dictate-en-formatted",
}
DICTATION = {"med-term", "med-dictate"}


def source(script, *args):
    cmd = [sys.executable, str(SCORER / "sources" / script), *map(str, args)]
    return [json.loads(line) for line in subprocess.check_output(cmd).splitlines()]


def public_rows(name, folder, limit, decoder):
    loader = {"multimed": ("multimed.py",), "med-dictate": ("meddictate.py",)}
    rows = source(*loader.get(name, ("manifest.py", name)))
    refs = {rb.row_key(r): r for r in rows}
    if not refs or len(refs) != len(rows):
        raise ValueError("Empty or duplicate public reference IDs")
    wavs = source("audio.py", "fetch-set", DATASETS[name], folder, "--decoder", decoder,
                  *(["--limit", limit] if limit else []))
    keys = [rb.row_key(w) for w in wavs]
    if (len(set(keys)) != len(keys) or not set(keys) <= refs.keys()
            or len(keys) != min(limit or len(refs), len(refs))):
        raise ValueError("Audio and reference IDs differ")
    return [dict(refs[rb.row_key(w)], audio=w["audio"], scenario=w["scenario"],
                 reference_form=w["reference_form"]) for w in wavs]


def local_rows(path, limit):
    rows = list(islice(rb.read_rows(path), limit))
    for item in rows:
        if not isinstance(item.get("audio"), str) or not item["audio"].strip():
            raise ValueError(f"Missing WAV path for {rb.row_key(item)}")
        audio = (path.parent / item["audio"]).resolve()
        with wave.open(str(audio), "rb") as wav:
            if not wav.getnframes():
                raise ValueError(f"Empty WAV for {rb.row_key(item)}")
        item["audio"] = str(audio)
    return rows


def preflight(vendors, mode, formatted):
    if len(set(vendors)) != len(vendors):
        raise ValueError("Supply each provider once")
    if mode == "live" or "gemini" in vendors:
        if not shutil.which("ffmpeg"):
            raise ValueError("Install FFmpeg for live or Gemini capture")
    for vendor in vendors:
        if vendor == "microsoft":
            keys = (["AZURE_FOUNDRY_SPEECH_ENDPOINT_2", "AZURE_FOUNDRY_API_KEY_2"] if mode == "live"
                    else ["AZURE_FOUNDRY_SPEECH_ENDPOINT", "AZURE_FOUNDRY_API_KEY"])
        elif vendor == "google":
            keys = ["GOOGLE_EVAL_PROJECT"] + (["GOOGLE_EVAL_BUCKET"] if mode == "batch" else [])
        elif vendor == "gemini":
            if mode == "live":
                raise ValueError("Gemini supports batch only")
            keys = ["VERTEX_EVAL_PROJECT"]
        elif vendor == "elevenlabs" and os.getenv("ELEVENLABS_API_KEY_2"):
            keys = []
        else:
            keys = [vendor.upper() + "_API_KEY"]
        missing = [key for key in keys if not os.getenv(key)]
        if missing:
            raise ValueError(f"Missing {', '.join(missing)} for {vendor}. Check --env-file.")
        recipe(vendor, mode, "formatted" if formatted else None, os.environ)


def run(args):
    load_settings(args.env_file)
    formatted = args.mode in ("dictation", "live-dictation")
    mode = "live" if args.mode in ("live", "live-dictation") else "batch"
    if formatted and args.dataset and args.dataset not in DICTATION:
        raise ValueError("Use med-term, med-dictate or your own written-note references for dictation")
    if args.vendors:
        preflight(args.vendors, mode, formatted)
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    refs, files, board_path = folder / "refs.jsonl", folder / "files.jsonl", folder / "board.json"
    runfile = folder / "run.json"
    config = canonical({"mode": args.mode, "vendors": args.vendors, "edition": args.edition})
    if args.vendors and runfile.exists() and runfile.read_bytes() != config:
        raise ValueError("Use a separate --out folder for different providers, mode or edition.")
    reserved = {refs, files, board_path, runfile, folder / "leaderboard.md"}
    reserved.update(folder / (name + ".jsonl") for name in VENDORS)
    for original in (args.refs, args.annotations):
        if original and original.resolve() in reserved:
            raise ValueError("Choose an output folder separate from your input files")
    if args.dataset and args.dataset != "primock" and args.decoder != "pinned" and not shutil.which("docker"):
        if not shutil.which("ffmpeg"):
            raise ValueError("Install FFmpeg (or Docker) to decode this dataset")
    rows = (public_rows(args.dataset, folder / "audio", args.limit, args.decoder)
            if args.dataset else local_rows(args.refs, args.limit))
    ref_bytes = b"".join(canonical(r) + b"\n" for r in rows)
    if refs.exists() and refs.read_bytes() != ref_bytes:
        raise ValueError("This folder already has different references. Choose a new --out folder.")
    atomic(refs, ref_bytes)
    board = rb.prepare([refs], args.annotations)
    manifest = (leaderboard.audio_manifest(refs) + "\n").encode()
    if files.exists() and files.read_bytes() != manifest:
        raise ValueError("Audio or settings changed. Choose a new --out folder.")
    board_data = rb.canonical(board) + b"\n"
    if board_path.exists() and board_path.read_bytes() != board_data:
        raise ValueError("Reference facts or annotations changed. Choose a new --out folder.")
    atomic(files, manifest)
    atomic(board_path, board_data)
    print(f"Prepared {len(rows)} {'recording' if len(rows) == 1 else 'recordings'} in {folder}", file=sys.stderr)
    if not args.vendors:
        return
    atomic(runfile, config)
    systems = {}
    for name in args.vendors:
        pred = folder / (name + ".jsonl")
        print(f"Capturing {name} ({args.mode})", file=sys.stderr)
        capture_main(["capture", str(files), str(pred), "--vendor", name, "--mode", mode,
                      "--edition", args.edition, "--store", str(folder / "receipts"),
                      *(["--dictation", "formatted"] if formatted else [])])
        systems[name] = pred
    table = leaderboard.compare_board(board, systems, show_targets=args.terms or bool(args.annotations))
    atomic(folder / "leaderboard.md", (table + "\n").encode())
    print(table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dataset", choices=sorted(DATASETS))
    inputs.add_argument("--refs", type=Path, help="Your JSONL with reference text and local WAV paths")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="First N recordings in source order")
    parser.add_argument("--mode", choices=["batch", "live", "dictation", "live-dictation"], default="batch",
                        help="dictation and live-dictation request each provider's formatted output")
    parser.add_argument("--vendors", choices=sorted(VENDORS), nargs="+",
                        help="Send audio to these providers. Omit to prepare files only.")
    parser.add_argument("--edition", default="run-1", help="Name for this capture window")
    parser.add_argument("--decoder", choices=["auto", "local", "pinned"], default="auto",
                        help="auto uses Docker when installed, otherwise the local FFmpeg")
    parser.add_argument("--terms", action="store_true", help="Show retention of clinical terms from references")
    parser.add_argument("--annotations", type=Path, help="Approved reference terms, checked before capture")
    parser.add_argument("--env-file", type=Path, help="Load keys from this file, e.g. .env")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        run(args)
    except (ValueError, OSError, wave.Error, EOFError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
