from ..core import event_text

MODEL = "nova-3-medical"


def settings(mode, env):
    from ..core import base_request

    return base_request("deepgram", mode, env)


def run(config, audio, archive, env):
    archive.request(
        "result",
        "POST",
        config["endpoint"],
        params=params(config),
        headers={
            "Authorization": "Token " + env["DEEPGRAM_API_KEY"],
            "Content-Type": "audio/wav",
        },
        data=audio,
    )


def params(config):
    return {
        k: str(v).lower() if isinstance(v, bool) else v
        for k, v in config["parameters"].items()
    }


def identity(meta):
    info = meta.get("model_info") or {}
    models = [info] if "name" in info else list(info.values())
    if models and not any(m.get("name") in {"medical-nova-3", MODEL} for m in models):
        raise ValueError("Deepgram did not confirm Nova-3 Medical")
    return {"model_info": info, "evidence": "reported" if models else "not reported"}


def extract(config, archive):
    body = archive.body("result")
    reported = identity(body.get("metadata", {}))
    alt = body["results"]["channels"][0]["alternatives"][0]
    if str(config.get("parameters", {}).get("dictation")).lower() == "true":
        # The flat transcript discards line breaks even when dictation rendered them.
        value = alt["paragraphs"]["transcript"].strip()
    else:
        value = alt["transcript"]
    return event_text(value), reported
