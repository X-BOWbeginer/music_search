"""Download pinned SHS100K-A2A corpus shards, relevance labels and metadata."""
import concurrent.futures
import hashlib
from pathlib import Path
import time

import requests

DATA = Path("data/shs")
REVISION = "c03fd2822b509053a25b42b8cbdbd582e683e736"
DATASET = "Wissam42/SHS100K-A2A"
BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
LIST = "https://raw.githubusercontent.com/NovaFrost/SHS100K/afabd073ebb71b4e0f75a70c2d44beb4888ccb26/list"


def fetch(url, path, size, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(7):
        try:
            if not path.exists():
                start = part.stat().st_size if part.exists() else 0
                if start < size:
                    headers = {"Range": f"bytes={start}-"} if start else {}
                    with requests.get(url, headers=headers, stream=True, timeout=(15, 90)) as reply:
                        reply.raise_for_status()
                        if reply.status_code == 206:
                            if not reply.headers["Content-Range"].startswith(f"bytes {start}-"):
                                raise ValueError("Unexpected start of returned range")
                        else:
                            start = 0
                        with part.open("ab" if start else "wb") as out:
                            for chunk in reply.iter_content(1024 * 1024):
                                out.write(chunk)
            source = path if path.exists() else part
            if source.stat().st_size != size:
                raise OSError(f"Incomplete file {path}")
            with source.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != digest:
                if source == part:
                    part.unlink()
                raise OSError(f"Checksum failure {path}")
            if source != path:
                part.replace(path)
            print("Verified", path.name, size, flush=True)
            return size
        except (requests.RequestException, OSError) as exc:
            print("Retry", path.name, type(exc).__name__, flush=True)
            if attempt == 6:
                raise
            time.sleep(2**attempt)


def run():
    started = time.monotonic()
    fetch(LIST, DATA / "list", 10797381,
          "f80743e4493c565d131cd0ee6eb9ca8f3b5ddae0365b519837256055ef57dcab")
    fetch(BASE + "/qrels/test-00000-of-00001.parquet", DATA / "qrels.parquet", 62487,
          "508bc03f7a93b1822a1c7940d7e20c114d4959c580121263dbd5162e01e36c34")
    url = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}/corpus"
    reply = requests.get(url, timeout=40)
    reply.raise_for_status()
    shards = reply.json()
    expected = {f"corpus/test-{i:05d}-of-00052.parquet" for i in range(52)}
    assert {item["path"] for item in shards} == expected
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        jobs = [pool.submit(fetch, BASE + "/" + s["path"], DATA / s["path"],
                            s["size"], s["lfs"]["oid"]) for s in shards]
        total = sum(job.result() for job in jobs)
    print(f"Verified {total} bytes in {time.monotonic() - started:.1f} seconds")


if __name__ == "__main__":
    run()
