"""Classify recordings and select the reference appropriate to the intended transcript."""
import argparse
import hashlib
import json
from pathlib import Path

SCENARIOS = {"conversation", "natural_dictation", "command_dictation", "read_speech",
             "isolated_term", "other_clinical"}
PUBLIC_DEFAULTS = {"primock57": "conversation", "fareez-osce": "conversation",
                   "multimed-en": "other_clinical", "med-term-en": "command_dictation",
                   "med-dictate-en-formatted": "command_dictation"}
EKA_CONTEXT = {"conversation": "conversation", "narration_entity": "isolated_term",
               "narration_sentence": "read_speech"}


def task_for(row, form=None):
    scenario = row.get("scenario")
    if scenario is None:
        scenario = (EKA_CONTEXT.get(row.get("recording_context")) if row["dataset"] == "eka-en"
                    else PUBLIC_DEFAULTS.get(row["dataset"]))
    if scenario not in SCENARIOS:
        raise ValueError(f"give {row['dataset']}/{row['id']} a supported scenario")
    selected = form or row.get("reference_form") or ("formatted" if scenario == "command_dictation" else "spoken")
    if selected not in ("spoken", "formatted") or (selected == "formatted" and scenario != "command_dictation"):
        raise ValueError("formatted references require command dictation; other cases use spoken")
    condition = ("formatted" if selected == "formatted" else "literal") if scenario == "command_dictation" else "standard"
    return {"scenario": scenario, "reference_form": selected, "condition": condition}


def reference_view(row, form=None):
    task = task_for(row, form)
    original = row.get("reference_form") or (
        "formatted" if row["dataset"] in ("med-term-en", "med-dictate-en-formatted") else "spoken")
    target = task["reference_form"]
    if target == original:
        return {**row, **task}
    text = row.get("reference_" + target)
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"missing {target} reference for {row['id']}")
    # Original character offsets, formatted drug terms and review decisions cannot cross reference views.
    result = {k: v for k, v in row.items() if k not in
              {"targets", "source_entities", "formatting_terms", "target_terms", "reference_sha256"}}
    if "target_terms_" + target in row:
        result["target_terms"] = row["target_terms_" + target]
    return {**result, **task, "reference": text, "reference_sha256": hashlib.sha256(text.encode()).hexdigest()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("references", type=Path)
    cli.add_argument("--form", choices=("spoken", "formatted"), help="choose an alternate publisher-provided view")
    args = cli.parse_args()
    with args.references.open(encoding="utf-8") as records:
        for row in map(json.loads, records):
            print(json.dumps(reference_view(row, args.form), ensure_ascii=False))


if __name__ == "__main__":
    main()
