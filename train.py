"""Train the toy 2D diffusion model on the spiral dataset (H100)."""
import time

import torch
from torch.utils.data import DataLoader

from dataset import SpiralDataset
from diffusion import DDPMSchedule
from model import NoisePredictor

TIMESTEPS = 200
EPOCHS = 60
BATCH_SIZE = 1024
LR = 2e-3


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    ds = SpiralDataset(n_points=100_000, noise=0.05, turns=2.0, seed=0)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    schedule = DDPMSchedule(timesteps=TIMESTEPS, device=device)
    model = NoisePredictor().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    step = 0
    t0 = time.time()
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        for x0 in dl:
            x0 = x0.to(device)
            t = torch.randint(0, TIMESTEPS, (x0.shape[0],), device=device)
            noise = torch.randn_like(x0)
            x_t = schedule.q_sample(x0, t, noise)

            pred_noise = model(x_t, t)
            loss = torch.nn.functional.mse_loss(pred_noise, noise)

            opt.zero_grad()
            loss.backward()
            opt.step()

            epoch_loss += loss.item()
            step += 1

        if epoch % 5 == 0 or epoch == EPOCHS - 1:
            print(f"epoch {epoch:3d}  loss {epoch_loss / len(dl):.4f}  elapsed {time.time() - t0:.1f}s")

    torch.save(
        {"model_state": model.state_dict(), "timesteps": TIMESTEPS},
        "checkpoints/diffusion.pt",
    )
    print("saved checkpoint. total time:", time.time() - t0, "s")


if __name__ == "__main__":
    main()
