"""Render command-formatted notes from saved transcripts without contacting a vendor."""

import argparse
import json
from pathlib import Path
from .core import atomic, canonical
from .renderer import format_dictation


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("predictions", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()

    def read(path):
        rows = [json.loads(l) for l in path.open() if l.strip()]
        by_id = {(r["dataset"], r["id"]): r for r in rows}
        if len(by_id) != len(rows):
            raise ValueError("duplicate dataset/id")
        return by_id

    metadata, preds = read(args.manifest), read(args.predictions)
    if not preds.keys() <= metadata.keys():
        raise ValueError("predictions outside manifest")
    output = []
    for key, item in preds.items():
        row = metadata[key]
        if (
            row.get("reference_form") == "formatted"
            and row.get("scenario") == "command_dictation"
            and item.get("status") in {"ok", "empty"}
        ):
            raw = item["prediction"]
            if not isinstance(raw, str):
                raise ValueError("expected transcript")
            item = {
                **item,
                "original_prediction": raw,
                "prediction": format_dictation(raw, "paired"),
                "renderer": "paired-layout-v1",
            }
        output.append(item)
    atomic(args.output, b"".join(canonical(item) + b"\n" for item in output))


if __name__ == "__main__":
    main()
