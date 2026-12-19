"""Check inference equivalence and compare the same signal in different contexts."""
import numpy as np
import pandas as pd
import soxr
import torch

from dataset import FPS, RATE
from experiment8.features import ROOT, SETS, excerpts, rows
from experiment9.encode import CACHE as WHOLE
from experiment10.encode import CACHE, OUTPUT, WINDOWS, contexts


def unit(x, mean, std):
    y = (x - mean) / std
    return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-8)


@torch.inference_mode()
def check_model():
    from data.model.modeling_MERT import MERTModel

    model = MERTModel.from_pretrained("data/model").eval()
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
            module.half()
    model.cuda()
    row = rows("Covers80")[0]
    signal = soxr.resample(next(excerpts(row))[1], RATE, 24000)
    with np.load(CACHE / "Covers80" / (row["track"] + ".npz")) as data:
        for w in WINDOWS:
            # Check an interior block against the unmodified 24-layer forward call.
            x = torch.from_numpy(contexts(signal, w)[1:2].copy()).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                states = model(x, output_hidden_states=True).hidden_states
                expected = states[9][0].float().reshape(-1, 15, 1024).mean(1).cpu()
            actual = torch.from_numpy(data[f"{w}_full"][w*FPS:2*w*FPS])
            similarity = torch.nn.functional.cosine_similarity(expected, actual)
            print("Native check", w, similarity.min().item())
            assert similarity.min() > .9999


def check_features(dataset, row, mean, std):
    file = dataset + "/" + row["track"] + ".npz"
    with np.load(CACHE / file) as new, np.load(ROOT / "MERT" / file) as old, np.load(WHOLE / file) as whole:
        n = len(whole["9_full"])
        candidates = {5: old["9_full"], 0: whole["9_full"]}
        candidates.update({w: new[f"{w}_full"] for w in WINDOWS})
        assert all(x.shape == (n, 1024) and np.isfinite(x).all() for x in candidates.values())
        if row.get("role") == "distractor":
            return
        center = int(row["starts"].split()[1]) / RATE
        for seconds in (5, *WINDOWS):
            query = unit(whole[f"9_{seconds}_1"], mean, std)
            start = min(max(round((center - seconds/2)*FPS), 0), n - len(query))
            for w, x in candidates.items():
                reference = unit(x[start:start+len(query)], mean, std)
                cosine = (query * reference).sum(1).mean()
                yield dict(dataset=dataset, track=row["track"], seconds=seconds, window=w, cosine=cosine)


def diagnostic():
    with np.load("frame_processing/results/All_fit.npz") as f:
        mean, std = (f[k][8192:9216] for k in ("mean", "std"))
    result = pd.DataFrame([item for d in SETS for row in rows(d)
                           for item in check_features(d, row, mean, std)])
    assert len(result) == 220 * 5 * 6
    result.to_csv(OUTPUT / "same_audio.csv", index=False)
    print(result.groupby(["dataset", "seconds", "window"]).cosine.mean().unstack().round(3))


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_model()
    diagnostic()
