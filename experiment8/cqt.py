"""Prepare both official CQT front ends from independent excerpts."""
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np
import soxr
from scipy.fft import fft

from data.hunter.src.cqt import PyCqt
from experiment8.features import ROOT, SETS, excerpts, rows

KERNEL = PyCqt(16000, .04)._kernel


def hunter(audio):
    signal = audio / max(.001, np.abs(audio).max()) * .999
    width = KERNEL.shape[1]
    frames = len(signal) // 640
    padded = np.pad(signal, (width - 640) // 2)
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)[::640][:frames]
    values = []
    for i in range(0, frames, 64):
        spectra = fft(windows[i:i+64].astype(np.float64))
        values.append(np.abs(KERNEL @ spectra.T).T)
    cqt = np.concatenate(values) + 1e-9
    return (20 * np.log10(cqt / cqt.max())).astype(np.float32)


def prepare(item):
    name, row = item
    dest = ROOT / "cqt" / name / (row["track"] + ".npz")
    if dest.exists():
        return
    out = {}
    for key, audio in excerpts(row):
        out["h" + key] = hunter(audio)
        signal = soxr.resample(audio, 16000, 22050)
        out["v" + key] = np.abs(librosa.cqt(signal, sr=22050, hop_length=512)).T.astype(np.float16)
    temp = dest.with_suffix(".tmp.npz")
    np.savez(temp, **out)
    temp.replace(dest)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as workers:
        for name in SETS:
            (ROOT / "cqt" / name).mkdir(parents=True, exist_ok=True)
            for i, _ in enumerate(workers.map(prepare, [(name, r) for r in rows(name)])):
                if i % 10 == 9:
                    print(name, i + 1)
