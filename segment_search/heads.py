"""Fetch the official MERIT weights and apply the three frozen projection heads."""

import hashlib
from urllib.request import urlopen

import torch
from torch import nn
import torch.nn.functional as F

from dataset import DATA

REVISION = "a85df30eca1ba112eb594285f3ba1d96488e7883"
BASE = f"https://huggingface.co/amaai-lab/merit/resolve/{REVISION}"
CHECKSUMS = {
    "mel": "d40dbf84ee023b38ad4de766732a9c54a888e326598be0ddfdb4b29f3e98323e",
    "rhy": "242c6552cb096141bb8dc2ba48a46eec3477549008ff380d70c10a9b2b506d39",
    "tim": "9b44d58f20afacea43e2269958d07ac6fabeda3a1d14cda3261767551a386f49",
}


def load_head(name):
    path = DATA / "merit" / f"{name}.pt"
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(f"{BASE}/head_{name}/best_head.pt", timeout=90) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Invalid checkpoint for {name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = nn.Sequential(nn.Linear(5120, 512), nn.ReLU(), nn.Linear(512, 128, bias=False))
    model.load_state_dict({key.removeprefix("net."): value
                           for key, value in checkpoint["state_dict"].items()})
    return model.eval()


def project(x, heads):
    backbone = x[:, :5120]
    return {
        "E": F.normalize(heads["mel"](backbone)),
        "F": F.normalize(heads["rhy"](backbone)),
        "G": F.normalize(heads["tim"](backbone)),
        "I": F.normalize(backbone),
        "J": F.normalize(x[:, 5120:]),
    }


if __name__ == "__main__":
    for head in CHECKSUMS:
        print(head, load_head(head))
