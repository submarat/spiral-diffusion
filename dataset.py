"""2D spiral toy dataset used to train the diffusion model."""
import numpy as np
import torch


def make_spiral(n_points: int, noise: float = 0.05, turns: float = 2.0, seed: int | None = None) -> np.ndarray:
    """Sample points along an Archimedean spiral, with roughly uniform arc-length density.

    Returns an (n_points, 2) float32 array scaled to fit comfortably in [-3, 3]^2.
    """
    rng = np.random.default_rng(seed)
    # sqrt-spaced parameter gives ~uniform density along the spiral arc
    # (linear radius growth means arc length grows faster at large radius).
    u = np.sqrt(rng.uniform(0.0, 1.0, size=n_points))
    theta = u * turns * 2 * np.pi
    r = theta
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    pts = np.stack([x, y], axis=1)
    pts += rng.normal(0.0, noise, size=pts.shape) * (r[:, None] * 0.15 + 0.3)

    scale = np.abs(pts).max()
    pts = pts / scale * 2.6
    return pts.astype(np.float32)


class SpiralDataset(torch.utils.data.Dataset):
    def __init__(self, n_points: int = 100_000, noise: float = 0.05, turns: float = 2.0, seed: int = 0):
        self.data = torch.from_numpy(make_spiral(n_points, noise=noise, turns=turns, seed=seed))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


if __name__ == "__main__":
    pts = make_spiral(2000, seed=0)
    print("shape", pts.shape, "min", pts.min(axis=0), "max", pts.max(axis=0))
    np.save("data/spiral_reference.npy", make_spiral(4000, noise=0.0, seed=1))
