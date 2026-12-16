import json
from urllib.parse import urlsplit
from ..core import model_identity, event_text


def settings(mode, env):
    from ..core import base_request

    return base_request("microsoft", mode, env)


def run(cfg, audio, arc, env):
    arc.request(
        "result",
        "POST",
        cfg["endpoint"],
        timeout=(240, 1200),
        headers={"Ocp-Apim-Subscription-Key": env["AZURE_FOUNDRY_API_KEY"]},
        files={"audio": ("audio.wav", audio, "audio/wav")},
        data={"definition": json.dumps(cfg["parameters"])},
    )


def extract(cfg, arc):
    body = arc.body("result")
    return " ".join(
        event_text(p["text"]) for p in body["combinedPhrases"]
    ), model_identity(body, cfg["model"])
