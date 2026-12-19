"""Frozen specialist models using their published context and pooling settings."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from experiment8.features import ROOT, SETS, rows

sys.path[:0] = ["data/main", "data/hunter"]
from data.main.model.nets import CQTNet
from data.old.model.nets import CQTNet as Original
from src.model import Model


def load_models():
    hunter = Path("data/hunter/pretrain_model")
    models = {
        "CoverHunter": Model(yaml.safe_load((hunter / "config/hparams.yaml").read_text())),
        "VINet": Original(),
        "MIREX": CQTNet(40, 512),
    }
    for name, model in models.items():
        if name == "CoverHunter":
            path = hunter / "pt_model/g_00000040"
            key = "generator"
        else:
            folder = "Discogs-VINet" + ("-MIREX-full_set" if name == "MIREX" else "")
            path = Path("data/main/logs/checkpoints") / folder / "model_checkpoint.pth"
            key = "model_state_dict"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)[key])
        model.eval().cuda()
    return models


def inputs(name, x):
    if name == "CoverHunter":
        size = 3375
        starts = range(0, max(1, len(x) - size), size)
        padded = np.pad(x, ((0, max(0, size - len(x))), (0, 0)), constant_values=-100)
        return np.stack([padded[i:i+size].reshape(-1, 3, 96).mean(1) for i in starts])
    size = max(8000 if name == "VINet" else 7600, len(x) // 20 * 20)
    x = np.pad(x[:size].astype(np.float32), ((0, max(0, size - len(x))), (0, 0)))
    x = x.reshape(-1, 20, 84).mean(1)
    return (x.T / (x.max() + 1e-6))[None, None]


@torch.inference_mode()
def encode(model, name, data, repeat=False):
    prefix = "h" if name == "CoverHunter" else "v"
    groups = {}
    for key in data.files:
        if key.startswith(prefix):
            cqt = data[key]
            if repeat:
                if key[1:] == "full":
                    continue
                size = {"CoverHunter": 3375, "VINet": 8000, "MIREX": 7600}[name]
                cqt = np.tile(cqt, ((size + len(cqt) - 1) // len(cqt), 1))[:size]
            x = inputs(name, cqt)
            groups.setdefault(x.shape[1:], {})[key[1:]] = x
    out = {}
    for group in groups.values():
        x = torch.from_numpy(np.concatenate(list(group.values()))).cuda()
        values = torch.nn.functional.normalize(model(x)).cpu().numpy()
        bounds = np.cumsum([len(v) for v in group.values()])[:-1]
        out.update(zip(group, np.split(values, bounds)))
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", action="store_true")
    repeat = parser.parse_args().repeat
    torch.set_num_threads(3)
    models = load_models()
    for dataset in SETS:
        for i, row in enumerate(rows(dataset)):
            file = Path(dataset, row["track"] + ".npz")
            source = ROOT / "cqt" / file
            with np.load(source) as data:
                for name, model in models.items():
                    path = ROOT / "gpu" / (name + ("-repeat" if repeat else "")) / file
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not path.exists():
                        temp = path.with_suffix(".tmp.npz")
                        result = encode(model, name, data, repeat)
                        if repeat:
                            with np.load(ROOT / "gpu" / name / file) as original:
                                result["full"] = original["full"]
                        np.savez(temp, **result)
                        temp.replace(path)
            if i % 10 == 9:
                print(dataset, i + 1)

