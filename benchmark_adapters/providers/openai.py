from ..core import model_identity, text_field


def settings(mode, env):
    from ..core import base_request

    return base_request("openai", mode, env)


def audio_format(audio):
    # A tagless MP3 starts with an MPEG layer III frame header.
    frame = (
        len(audio) >= 4
        and audio[0] == 0xFF
        and audio[1] & 0xE6 == 0xE2
        and (audio[1] >> 3) & 3 != 1
        and audio[2] >> 4 not in (0, 15)
        and audio[2] & 0x0C != 0x0C
    )
    if audio.startswith(b"ID3") or frame:
        return "mp3", "audio/mpeg"
    if audio.startswith(b"fLaC"):
        return "flac", "audio/flac"
    return "wav", "audio/wav"


def run(cfg, audio, arc, env):
    suffix, mime = audio_format(audio)
    arc.request(
        "result",
        "POST",
        cfg["endpoint"],
        headers={"Authorization": "Bearer " + env["OPENAI_API_KEY"]},
        files={"file": ("audio." + suffix, audio, mime)},
        data=cfg["parameters"],
    )


def extract(cfg, arc):
    body = arc.body("result")
    return text_field(body), model_identity(body, cfg["model"])
