import json
from .async_jobs import poll
from ..core import event_text


def settings(mode, env):
    from ..core import base_request

    return base_request("speechmatics", mode, env)


def run(cfg, audio, arc, env):
    auth = {"Authorization": "Bearer " + env["SPEECHMATICS_API_KEY"]}
    job = arc.request(
        "job",
        "POST",
        cfg["endpoint"],
        headers=auth,
        data={"config": json.dumps(cfg["parameters"])},
        files={"data_file": ("audio.wav", audio, "audio/wav")},
    )
    target = cfg["endpoint"] + "/" + job["id"]
    poll(arc, target, auth, lambda item: item["job"]["status"])
    arc.request(
        "result",
        "GET",
        target + "/transcript",
        headers=auth,
        params={"format": "json-v2"},
    )


def extract(cfg, arc):
    body = arc.body("result")
    options = arc.body("finished")["job"]["config"]["transcription_config"]
    if (
        options.get("operating_point") != "enhanced"
        or options.get("domain") != "medical"
    ):
        raise ValueError("Speechmatics medical configuration mismatch")
    words = []
    for part in body["results"]:
        word = event_text(part["alternatives"][0]["content"])
        words.append(word if part.get("attaches_to") == "previous" else " " + word)
    return "".join(words).strip(), {
        "model": "enhanced-medical",
        "version": body.get("metadata", {}).get("engine_version"),
        "evidence": "configuration confirmed",
    }
