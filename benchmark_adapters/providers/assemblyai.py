from .async_jobs import poll
from ..core import model_identity, text_field


def settings(mode, env):
    from ..core import base_request

    return base_request("assemblyai", mode, env)


def run(cfg, audio, arc, env):
    headers = {"Authorization": env["ASSEMBLYAI_API_KEY"]}
    upload = arc.request(
        "upload",
        "POST",
        "https://api.assemblyai.com/v2/upload",
        headers=headers,
        data=audio,
    )
    job = arc.request(
        "job",
        "POST",
        cfg["endpoint"],
        headers=headers,
        json={**cfg["parameters"], "audio_url": upload["upload_url"]},
    )
    poll(arc, cfg["endpoint"] + "/" + job["id"], headers, lambda body: body["status"])


def extract(cfg, arc):
    body = arc.body("finished")
    if body.get("domain") != cfg["parameters"]["domain"] or body.get("warnings"):
        raise ValueError("medical domain or job warnings need review")
    if not body.get("speech_model_used"):
        raise ValueError("missing AssemblyAI model receipt")
    return text_field(body), model_identity(
        body, cfg["model"], field="speech_model_used"
    )
