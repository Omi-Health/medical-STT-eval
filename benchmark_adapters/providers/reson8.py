from ..core import model_identity, text_field


def settings(mode, env):
    from ..core import base_request

    return base_request("reson8", mode, env)


def run(cfg, audio, arc, env):
    arc.request(
        "result",
        "POST",
        cfg["endpoint"],
        data=audio,
        params=cfg["parameters"],
        headers={
            "Authorization": "ApiKey " + env["RESON8_API_KEY"],
            "Content-Type": "application/octet-stream",
        },
    )


def extract(cfg, arc):
    body = arc.body("result")
    return text_field(body), model_identity(body, cfg["model"])
