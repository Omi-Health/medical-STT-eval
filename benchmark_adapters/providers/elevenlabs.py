"""Scribe v3 files and ElevenAgents' separate medical recognition model."""

from ..core import model_identity, text_field


def settings(mode, env):
    from ..core import base_request

    return base_request("elevenlabs", mode, env)


def auth(env):
    return {"xi-api-key": env.get("ELEVENLABS_API_KEY_2") or env["ELEVENLABS_API_KEY"]}


def run(config, wire, archive, env):
    archive.request(
        "result",
        "POST",
        config["endpoint"],
        headers=auth(env),
        files={"file": ("audio.wav", wire, "audio/wav")},
        data=config["parameters"],
    )


def extract(config, archive):
    response = archive.body("result")
    field = "model_id" if "model_id" in response else "model"
    identity = model_identity(response, config["model"], field=field)
    original = text_field(response)
    if "transcript_edit" in config["parameters"]:
        edited = response.get("edited_transcript")
        if not isinstance(edited, dict) or edited.get("kind") != "transcript":
            raise ValueError(
                "Scribe returned no completed edit; original remains archived"
            )
        return text_field(edited), identity
    return original, identity
