"""Fetch only ID manifests, never audio or the full archive."""
import zlib
from urllib.request import Request, urlopen

from experiment8.features import ROOT

ROOT.mkdir(exist_ok=True, parents=True)
for split in ("TRAIN", "TEST"):
    path = ROOT / split
    if not path.exists():
        url = "https://raw.githubusercontent.com/NovaFrost/SHS100K/afabd073ebb71b4e0f75a70c2d44beb4888ccb26/"
        path.write_bytes(urlopen(url + "SHS100K-" + split, timeout=60).read())

url = "https://zenodo.org/records/13983028/files/main.zip"
for name, start, end, checksum in [
    ("train", 82416283, 89878982, 2026494616),
    ("full", 967802265, 977961956, 3735548636),
]:
    path = ROOT / f"discogs_{name}.json"
    if path.exists():
        continue
    request = Request(url, headers={"Range": f"bytes={start}-{end-1}"})
    with urlopen(request, timeout=100) as response:
        assert response.status == 206
        raw = response.read()
    assert raw[:4] == b"PK\x03\x04" and len(raw) == end - start
    offset = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
    data = zlib.decompress(raw[offset:], -15)
    assert zlib.crc32(data) == checksum
    path.write_bytes(data)
    print(name, data[:180])
