"""Validate full-sequence lengths and compare a long input to the native model."""
import numpy as np
import soxr
import torch
from torch.nn.functional import cosine_similarity

from dataset import RATE
from experiment8.features import SETS, ROOT, rows, excerpts
from experiment9.encode import CACHE, LAYERS


@torch.inference_mode()
def check_native():
    from data.model.modeling_MERT import MERTModel

    model = MERTModel.from_pretrained("data/model").eval()
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
            module.half()
    model.cuda()
    row = min(rows("Covers80"), key=lambda r: float(r["seconds"]))
    audio = next(excerpts(row))[1]
    assert len(audio) > RATE * 90
    x = torch.from_numpy(np.pad(soxr.resample(audio, RATE, 24000), (0, 80)))[None].cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        states = model(x, output_hidden_states=True).hidden_states
    with np.load(CACHE / "Covers80" / (row["track"] + ".npz")) as saved:
        for i in LAYERS:
            actual = torch.from_numpy(saved[f"{i}_full"])
            expected = states[i][0, :len(actual)*15].float().reshape(-1, 15, 1024).mean(1).cpu()
            sim = cosine_similarity(expected, actual)
            print("Native model", row["track"], i, sim.mean().item(), sim.min().item())
            assert sim.mean() > .999


def check_frames(dataset):
    similarity = []
    count = 0
    for row in rows(dataset):
        file = row["track"] + ".npz"
        with np.load(CACHE / dataset / file) as new, np.load(ROOT / "MERT" / dataset / file) as old:
            keys = [k for k in old.files if k.startswith("9_")]
            for k in keys:
                ref = old[k]
                for layer in LAYERS:
                    x = new[str(layer) + k[1:]]
                    assert x.shape == ref.shape and np.isfinite(x).all()
                count += 1
                if k.startswith("9_5_"):
                    y = new[k]
                    sim = (ref*y).sum(1) / (np.linalg.norm(ref, axis=1)*np.linalg.norm(y, axis=1))
                    similarity.append(sim.mean())
    print(dataset, count, "sequences", len(similarity), "5s controls", np.mean(similarity), np.min(similarity))
    assert np.mean(similarity) > .999


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_native()
    for dataset in SETS:
        check_frames(dataset)
