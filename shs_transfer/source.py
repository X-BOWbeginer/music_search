"""Read bounded byte ranges from the pinned, public SHS100K-A2A corpus."""

from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import threading
import time

import pyarrow.parquet as pq
import requests

from shs_transfer import CACHE

ROOT = ("https://huggingface.co/datasets/Wissam42/SHS100K-A2A/resolve/"
        "c03fd2822b509053a25b42b8cbdbd582e683e736/")
LIST = "https://raw.githubusercontent.com/NovaFrost/SHS100K/afabd073ebb71b4e0f75a70c2d44beb4888ccb26/list"
BUDGET = 1_800_000_000
LOCK = threading.Lock()
LOG = CACHE / "transfers.tsv"


def fetch(url, path, count, start=0):
    """Cache complete requests. Reject a whole shard or an oversized response."""
    if path.exists():
        return path.read_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not 0 < count <= 32_000_000:
        raise ValueError(count)
    headers = {"Accept-Encoding": "identity"}
    if url != LIST:
        pos = f"-{count}" if start < 0 else f"{start}-{start + count - 1}"
        headers["Range"] = "bytes=" + pos
    for attempt in range(4):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(10, 60)) as r:
                r.raise_for_status()
                if url != LIST:
                    region = r.headers.get("Content-Range", "")
                    if r.status_code != 206 or (start >= 0 and not region.startswith(f"bytes {start}-")):
                        raise ValueError(f"Range unavailable: {r.status_code}, {region}")
                with LOCK:
                    used = sum(int(s.split()[0]) for s in LOG.read_text().splitlines())
                    if used + count > BUDGET:
                        raise ValueError("Transfer budget reached")
                    with LOG.open("a") as log:
                        print(count, path.relative_to(CACHE).as_posix(), file=log, sep="\t")
                data = r.raw.read(count)
                if len(data) == count:
                    temp = path.with_suffix(".part")
                    temp.write_bytes(data)
                    temp.replace(path)
                    return data
        except (requests.RequestException, OSError) as err:
            print("Retry", path.name, type(err).__name__)
        time.sleep(2**attempt)
    raise RuntimeError(path.name)


def shard(i):
    return ROOT + f"corpus/test-{i:05d}-of-00052.parquet"


def footer(i):
    end = fetch(shard(i), CACHE / "index" / f"{i}.footer", 8192, -1)
    size = int.from_bytes(end[-8:-4], "little")
    assert size + 8 <= len(end)
    return pq.read_metadata(io.BytesIO(b"PAR1" + end[-size-8:]))


def labels():
    data = fetch(ROOT + "qrels/test-00000-of-00001.parquet", CACHE / "qrels.parquet", 62487)
    return pq.read_table(io.BytesIO(data)).to_pandas()


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    if not LOG.exists():
        size = (CACHE / "list").stat().st_size if (CACHE / "list").exists() else 0
        LOG.write_text(f"{size}\tlist\n")
    fetch(LIST, CACHE / "list", 10797381)
    ids = labels()["query-id"].drop_duplicates().str.removeprefix("q-").tolist()
    offset = 0
    with ThreadPoolExecutor(5) as pool:
        for i, meta in enumerate(pool.map(footer, range(52))):
            for j in range(meta.num_row_groups):
                g = meta.row_group(j)
                subset = ids[offset:offset+g.num_rows]
                assert min(subset) == g.column(0).statistics.min
                assert max(subset) == g.column(0).statistics.max
                offset += g.num_rows
    assert offset == len(ids)
    print(len(ids), "labeled recordings indexed")


if __name__ == "__main__":
    prepare()
