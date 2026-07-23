"""Run the reverse (backward) diffusion process from random noise and save the full
per-step trajectory of every point, for animation in Manim.
"""
import numpy as np
import torch

from diffusion import DDPMSchedule
from model import NoisePredictor

N_POINTS = 60
SEED = 42


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load("checkpoints/diffusion.pt", map_location=device)
    T = ckpt["timesteps"]

    model = NoisePredictor().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    schedule = DDPMSchedule(timesteps=T, device=device)

    gen = torch.Generator(device=device).manual_seed(SEED)
    x_t = torch.randn(N_POINTS, 2, device=device, generator=gen)

    # trajectory[0] = x_T (pure noise) ... trajectory[T] = x_0 (denoised sample)
    trajectory = np.zeros((T + 1, N_POINTS, 2), dtype=np.float32)
    trajectory[0] = x_t.cpu().numpy()

    with torch.no_grad():
        for i, t in enumerate(reversed(range(T))):
            x_t = schedule.p_sample_step(model, x_t, t)
            trajectory[i + 1] = x_t.cpu().numpy()

    np.save("data/trajectory.npy", trajectory)
    print("saved trajectory", trajectory.shape)
    print("final sample mean/std:", trajectory[-1].mean(axis=0), trajectory[-1].std(axis=0))


if __name__ == "__main__":
    main()
