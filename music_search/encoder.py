"""Shared MERT layer 9 feature extraction and one-second-hop reference fusion."""
import numpy as np
import soxr
import torch
from torch.nn import functional as F

RATE = 24000
SECONDS = 5
FPS = 5
WIDTH = SECONDS * FPS
SAMPLES = RATE * SECONDS
SUPPORT = 80


def load_model():
    from data.model.modeling_MERT import MERTModel

    torch.set_num_threads(1)
    model = MERTModel.from_pretrained("data/model").eval()
    model.encoder.layers = model.encoder.layers[:9]
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
            module.half()
    return model.requires_grad_(False).cuda()


def forward(model, x):
    x = model.feature_extractor(x).transpose(1, 2)
    x = model.feature_projection(x)
    x = x + model.encoder.pos_conv_embed(x)
    for layer in model.encoder.layers:
        x = layer(x)[0]
    return x.float().reshape(len(x), WIDTH, 15, 1024).mean(2)


@torch.inference_mode()
def encode(model, chunks, batch=16):
    with torch.autocast("cuda", dtype=torch.float16):
        return torch.cat([forward(model, part.contiguous()) for part in chunks.split(batch)])


def audio_windows(signal, hop):
    padded = torch.from_numpy(np.pad(signal, (0, SAMPLES + SUPPORT))).cuda()
    count = (len(signal) // (RATE // FPS) + hop * FPS - 1) // (hop * FPS)
    return padded.unfold(0, SAMPLES + SUPPORT, RATE * hop)[:count]


def standardize(x, stats):
    mean, std = stats
    return F.normalize((x - mean) / std, dim=-1)


def fuse(raw, frames, stats):
    """Window i begins at second i. Fuse matching timestamps, including the tail."""
    views = standardize(raw, stats)
    merged = raw.new_zeros((frames, raw.shape[-1]))
    for shift in range(SECONDS):
        offset = shift * FPS
        if offset < frames:
            stream = views[shift::SECONDS].reshape(-1, raw.shape[-1])
            merged[offset:] += stream[:frames - offset]
    return F.normalize(merged, dim=1)


def waveform(samples, rate):
    if rate == RATE:
        return samples
    return soxr.resample(samples, rate, RATE)


def query_batch(model, clips, rate):
    signals = [np.pad(waveform(clip, rate), (0, SUPPORT)) for clip in clips]
    return encode(model, torch.from_numpy(np.stack(signals)).cuda())
