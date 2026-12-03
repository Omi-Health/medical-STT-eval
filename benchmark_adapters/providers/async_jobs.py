"""Resume an uploaded file or an accepted job; retain its final state before extraction."""

import time


def poll(archive, url, headers, unpack):
    if (archive.root / "finished.body.gz").exists():
        return archive.body("finished")
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        job = archive.request("poll", "GET", url, headers=headers)
        status = unpack(job)
        if status in {"done", "completed"}:
            (archive.root / "poll.body.gz").replace(archive.root / "finished.body.gz")
            return job
        if status not in {"queued", "running", "created", "transcribing", "processing"}:
            raise RuntimeError(f"terminal job status {status}")
        (archive.root / "poll.body.gz").unlink()
        time.sleep(1.5)
    raise TimeoutError("job is still at the provider; resume from saved submission")
