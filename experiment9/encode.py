"""Encode entire recordings and independent queries with unrestricted attention."""
import time
from pathlib import Path

import numpy as np
import soxr
import torch
import torch.nn.functional as F

from dataset import RATE, FPS, tracks, waveform
from experiment8.features import excerpts, rows

CACHE = Path("data/experiment9")
LAYERS = (7, 8, 9, 11)


def model_for_inference():
    from data.model.modeling_MERT import MERTModel

    model = MERTModel.from_pretrained("data/model").eval()
    model.encoder.layers = model.encoder.layers[:max(LAYERS)]
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
            module.half()
    return model.cuda()


def frontend(model, x):
    layers = model.feature_extractor.conv_layers
    if x.size(1) <= 24000 * 90:
        return model.feature_extractor(x)
    # Process channel groups over the entire waveform. GroupNorm is per channel.
    first = layers[0]
    norm = first.layer_norm
    assert norm.num_groups == norm.num_channels == 512
    size = (x.size(1) - 10) // 5 + 1
    y = torch.empty((1, 512, size), dtype=torch.float16, device=x.device)
    for i in range(0, 512, 32):
        part = slice(i, i + 32)
        values = F.conv1d(x[:, None], first.conv.weight[part], stride=5)
        values = F.group_norm(values, 32, norm.weight[part], norm.bias[part], norm.eps)
        y[:, part] = first.activation(values)
    del values
    for layer in layers[1:]:
        y = layer(y)
    return y


@torch.inference_mode()
def encode(model, audio):
    size = len(audio) * FPS // RATE
    x = torch.from_numpy(np.pad(soxr.resample(audio, RATE, 24000), (0, 80)))[None].cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        x = frontend(model, x).transpose(1, 2)
        assert size * 15 <= x.size(1) <= size * 15 + 15
        x = model.feature_projection(x)
        x = x + model.encoder.pos_conv_embed(x)
        outputs = {}
        for i, layer in enumerate(model.encoder.layers, 1):
            x = layer(x)[0]
            if i in LAYERS:
                frames = x[0, :size*15].float().reshape(size, 15, 1024).mean(1)
                outputs[i] = frames.cpu().numpy()
                assert np.isfinite(outputs[i]).all()
    return outputs


def run():
    torch.set_num_threads(1)
    torch.backends.cuda.enable_math_sdp(False)
    model = model_for_inference()
    start = time.monotonic()
    for name in ("dev", "Covers80", "SHS"):
        catalog = tracks("dev") if name == "dev" else rows(name)
        folder = CACHE / name
        folder.mkdir(exist_ok=True, parents=True)
        catalog.sort(key=lambda r: -float(r["seconds"]))
        for i, row in enumerate(catalog, 1):
            dest = folder / (row["track"] + ".npz")
            if dest.exists():
                continue
            source = [("full", waveform(row))] if name == "dev" else excerpts(row)
            out = {}
            for key, audio in source:
                for layer, frames in encode(model, audio).items():
                    out[f"{layer}_{key}"] = frames
            temp = dest.with_suffix(".tmp.npz")
            np.savez(temp, **out)
            temp.replace(dest)
            if i == 1 or i % 10 == 0:
                print(name, i, round(time.monotonic() - start, 1), torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    run()
