from ..core import model_identity, text_field


def settings(mode, env):
    from ..core import base_request

    return base_request("mistral", mode, env)


def run(cfg, audio, arc, env):
    arc.request(
        "result",
        "POST",
        cfg["endpoint"],
        headers={"Authorization": "Bearer " + env["MISTRAL_API_KEY"]},
        files={"file": ("audio.wav", audio, "audio/wav")},
        data=cfg["parameters"],
    )


def extract(cfg, arc):
    body = arc.body("result")
    return text_field(body), model_identity(body, cfg["model"])
