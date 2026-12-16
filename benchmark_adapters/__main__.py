"""Capture or rescore a local audio manifest with a documented vendor recipe."""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .core import (
    Archive,
    ROOT,
    VENDORS,
    atomic,
    canonical,
    capture,
    condition,
    digest,
    provider,
    recipe,
)


def choose(row, profiles, by_task, explicit, experimental=False):
    if explicit is not None:
        return condition(explicit), "explicit"
    if not by_task:
        return "standard", "standard"
    scenario = row.get("scenario")
    if not scenario:
        raise ValueError("provide scenario metadata to use --by-task")
    wanted = "standard"
    if scenario == "natural_dictation":
        wanted = "natural" if experimental else "standard"
    elif scenario == "command_dictation":
        if row.get("reference_form") not in {"spoken", "formatted"}:
            raise ValueError("command dictation requires a reference_form")
        wanted = "literal" if row["reference_form"] == "spoken" else "formatted"
    elif scenario not in {
        "conversation",
        "isolated_term",
        "other_clinical",
        "read_speech",
    }:
        raise ValueError("unknown scenario")
    entry = profiles.get(wanted)
    if not entry or entry["status"] == "unsupported":
        return "standard", wanted + " unavailable; standard output"
    if entry["status"] == "prompted" and not experimental:
        return "standard", wanted + " is experimental; standard output"
    if entry["status"] == "baseline":
        return "standard", wanted + " uses standard request"
    return wanted, entry["status"]


def replay(folder):
    arc = Archive(folder)
    claim = json.loads(arc.get("request.json"))
    cfg = claim["recipe"]
    module = provider(cfg["vendor"])
    if cfg["mode"] == "live":
        from .stream import extract

        return extract(module, cfg, arc)
    return module.extract(cfg, arc)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    post = cmd.add_parser("replay", help="Extract a saved raw response offline")
    post.add_argument("receipt", type=Path)
    get = cmd.add_parser(
        "capture",
        help="Read local WAV files; one saved capture per distinct wire request",
    )
    get.add_argument("manifest", type=Path)
    get.add_argument("predictions", type=Path)
    get.add_argument("--vendor", choices=sorted(VENDORS), required=True)
    get.add_argument("--mode", choices=("batch", "live"), required=True)
    opts = get.add_mutually_exclusive_group()
    opts.add_argument("--dictation", choices=("literal", "formatted", "true"))
    opts.add_argument("--by-task", action="store_true")
    get.add_argument(
        "--include-experimental",
        action="store_true",
        help="With --by-task, test prompted recognition or experimental note edits",
    )
    get.add_argument("--store", type=Path, required=True)
    get.add_argument(
        "--edition",
        required=True,
        help="Pinned model revision or stable capture window for a floating alias",
    )
    get.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    get.add_argument("--env-file", type=Path, help="Load credentials from this .env file")
    args = parser.parse_args(argv)
    if args.action == "capture" and args.env_file:
        from .settings import load_settings
        load_settings(args.env_file)
    if args.action == "replay":
        text, identity = replay(args.receipt)
        print(
            json.dumps({"prediction": text, "reported": identity}, ensure_ascii=False)
        )
        return
    profiles = json.loads((ROOT / "recipes" / (args.vendor + ".json")).read_bytes())[
        "modes"
    ][args.mode]
    rows = [json.loads(line) for line in args.manifest.open() if line.strip()]
    if len({(r["dataset"], r["id"]) for r in rows}) != len(rows):
        parser.error("duplicate dataset/id")

    def one(row):
        key = {"id": row["id"], "dataset": row["dataset"]}
        try:
            target, why = choose(
                row, profiles, args.by_task, args.dictation, args.include_experimental
            )
            cfg = recipe(
                args.vendor,
                args.mode,
                None if target == "standard" else target,
                os.environ,
            )
            path = row.get("audio") or row.get("path")
            if not isinstance(path, str):
                raise ValueError("audio path required")
            data = (args.manifest.parent / path).read_bytes()
            expected = row.get("sha256") or row.get("wire_sha256")
            if not expected or digest(data) != expected:
                raise ValueError("WAV checksum mismatch")
            from .stream import prepare_wire
            data = prepare_wire(cfg, data)
            res = capture(args.vendor, cfg, data, args.store, args.edition, os.environ)
            return {
                **key,
                "status": res["status"],
                "prediction": res["text"],
                "reported": res["reported"],
                "wire_sha256": res["wire_sha256"],
                "recipe_sha256": res["recipe_sha256"],
                "condition": target,
                "reason": why,
            }
        except Exception as e:
            # URLs in SDK exceptions can contain signed credentials. Keep details in local receipts.
            return {**key, "status": "failed", "error": type(e).__name__}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(one, rows))
    atomic(args.predictions, b"".join(canonical(r) + b"\n" for r in results))
    failed = sum(r["status"] == "failed" for r in results)
    print(
        f"{len(results)-failed}/{len(results)} succeeded; {failed} failed",
        file=sys.stderr,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
