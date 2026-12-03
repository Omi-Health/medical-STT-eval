from .async_jobs import poll
from ..core import text_field, model_identity


def settings(mode, env):
    from ..core import base_request

    return base_request("soniox", mode, env)


def run(cfg, audio, arc, env):
    import requests

    headers = {"Authorization": "Bearer " + env["SONIOX_API_KEY"]}
    upload = arc.request(
        "upload",
        "POST",
        "https://api.soniox.com/v1/files",
        headers=headers,
        files={"file": ("audio.wav", audio, "audio/wav")},
    )
    job = arc.request(
        "job",
        "POST",
        cfg["endpoint"],
        headers=headers,
        json={**cfg["parameters"], "file_id": upload["id"]},
    )
    url = cfg["endpoint"] + "/" + job["id"]
    poll(arc, url, headers, lambda row: row["status"])
    arc.request("result", "GET", url + "/transcript", headers=headers)
    if not (arc.root / "cleaned").exists():
        for target in (url, "https://api.soniox.com/v1/files/" + upload["id"]):
            response = requests.delete(target, headers=headers, timeout=30)
            if response.status_code != 404:
                response.raise_for_status()
        arc.put("cleaned", b"1")


def extract(cfg, arc):
    return text_field(arc.body("result")), model_identity(
        arc.body("finished"), cfg["model"]
    )
