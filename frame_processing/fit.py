"""Fit moment statistics and PCA using only development recording frames."""

import numpy as np
import torch

from dataset import tracks
from frame_processing import CHANNELS, DIM, RESULTS
from frame_processing.encode import directory, load
from frame_search.probe_features import WIDTH, coordinates

SPACES = ("L24", "R512", "All")
SMALL = ("L6", "L12", "L18")
CORE = ("raw", "center", "scale", "z", "drop5", "white")
EXTRA = ("pca512", "white512")


def methods(space):
    if space in SMALL or space.startswith(("Matched", "Uniform")):
        return ("z",)
    if space == "All":
        return CORE[:-1] + EXTRA
    return CORE + (EXTRA if space == "L24" else ())


def indices(space):
    if space == "R512":
        return coordinates()[WIDTH:]
    if space.startswith("Uniform"):
        seed = int(space.removeprefix("Uniform"))
        return np.random.default_rng(seed).choice(DIM, WIDTH, replace=False)
    if space.startswith("Matched"):
        return coordinates(int(space.removeprefix("Matched")))[WIDTH:]
    if space == "All":
        return slice(None)
    layer = int(space[1:])
    return slice((layer-1)*CHANNELS, layer*CHANNELS)


def batches():
    for row in tracks("dev"):
        frames, _ = load(row)
        for start in range(0, len(frames), 1024):
            yield frames[start:start+1024]


def moments():
    total = np.zeros(DIM)
    square = np.zeros(DIM)
    count = 0
    for batch in batches():
        total += batch.sum(axis=0, dtype=np.float64)
        square += np.einsum("ij,ij->j", batch, batch, dtype=np.float64)
        count += len(batch)
    mean = total/count
    std = np.sqrt(np.maximum(square/count - mean**2, 1e-12))
    print("Development frames", count, "min std", std.min())
    return mean.astype("float32"), std.astype("float32"), count


def eigenvectors(covariance, size):
    values, basis = np.linalg.eigh(covariance)
    return values[::-1][:size].copy(), basis[:, ::-1][:, :size].copy()


def exact_pca(x):
    covariance = x.T @ x / len(x)
    return eigenvectors(covariance, x.shape[1])


def global_pca(mean, count):
    """Approximate the top 512 PCs via streamed covariance subspace iteration."""
    rng = np.random.default_rng(42)
    basis = rng.standard_normal((DIM, 576), dtype=np.float32)
    center = torch.as_tensor(mean, device="cuda")
    for step in range(4):
        q = torch.as_tensor(basis, device="cuda")
        update = torch.zeros_like(q)
        for batch in batches():
            x = torch.from_numpy(batch.copy()).cuda().sub_(center)
            update.addmm_(x.T, x @ q)
        if step == 3:
            cov = (q.T @ update).cpu().numpy()/count
            values, rotation = eigenvectors((cov+cov.T)*.5, 512)
            return values, basis @ rotation
        basis = np.linalg.qr(update.cpu().numpy(), mode="reduced")[0]
        print("Global PCA step", step+1)


def run():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    RESULTS.mkdir(exist_ok=True)
    mean, std, count = moments()
    for space in (*SMALL, *SPACES):
        idx = indices(space)
        params = dict(mean=mean[idx], std=std[idx], n=count, cache=directory().name)
        if space == "All":
            values, basis = global_pca(mean, count)
        elif space in SPACES:
            x = np.concatenate([batch[:, idx].copy() for batch in batches()])
            values, basis = exact_pca(x.astype(np.float64)-params["mean"])
            del x
        if space in SPACES:
            assert values.min() > -1e-6 and np.isfinite(basis).all()
            params.update(values=values.astype("float32"), basis=basis.astype("float32"))
            print(space, len(values), "eigenvalues", values[0], values[-1])
        np.savez(RESULTS / f"{space}_fit.npz", **params)


if __name__ == "__main__":
    run()
