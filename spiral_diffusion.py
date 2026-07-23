"""Manim animations: randomly initialized 2D points get denoised by the learned
reverse diffusion process until they land on the spiral data manifold.

Two variants share this scene, differing only in how the reverse step was
computed when the trajectory was pre-sampled (see sample.py vs sample_deterministic.py):
  - ReverseDiffusion: DDPM ancestral sampling, injects random noise at every step.
  - ReverseDiffusionDeterministic: DDIM (eta=0), same trained model, no injected noise.

Run with, e.g.:
    manim -pqh scripts/spiral_diffusion.py ReverseDiffusion
    manim -pqh scripts/spiral_diffusion.py ReverseDiffusionDeterministic
"""
import matplotlib as mpl
import matplotlib.colors as mcolors
import numpy as np
from manim import *

DATA_DIR = "data"
SCALE = 1.55  # data units -> manim units


def load_data(trajectory_file: str):
    trajectory = np.load(f"{DATA_DIR}/{trajectory_file}")  # (T+1, N, 2)
    reference = np.load(f"{DATA_DIR}/spiral_reference.npy")  # (M, 2), noise-free curve
    return trajectory, reference


def point_colors(final_xy: np.ndarray) -> list:
    r = np.linalg.norm(final_xy, axis=1)
    r_norm = r / (r.max() + 1e-8)
    cmap = mpl.colormaps["turbo"]
    return [mcolors.to_hex(cmap(v)) for v in r_norm]


class _ReverseDiffusionScene(Scene):
    TRAJECTORY_FILE = "trajectory.npy"
    METHOD_LABEL = "DDPM (stochastic)"
    METHOD_COLOR = BLUE_B

    def construct(self):
        trajectory, reference = load_data(self.TRAJECTORY_FILE)
        T = trajectory.shape[0] - 1
        n_points = trajectory.shape[1]
        colors = point_colors(trajectory[-1])

        def to_manim(xy):
            return np.array([xy[0] * SCALE, xy[1] * SCALE, 0.0])

        title = Text("Reverse Diffusion on a 2D Spiral", font_size=36).to_edge(UP)
        method_label = Text(self.METHOD_LABEL, font_size=24, color=self.METHOD_COLOR).to_corner(UL).shift(DOWN * 1.6)
        self.play(Write(title), FadeIn(method_label))

        # --- show the target data distribution first, for context ---
        ref_dots = VGroup(*[
            Dot(to_manim(p), radius=0.012, color=GREY_B, fill_opacity=0.6)
            for p in reference[::4]
        ])
        target_label = Text("Target: points sampled from a spiral", font_size=26).next_to(title, DOWN)
        self.play(FadeIn(ref_dots, lag_ratio=0.001), FadeIn(target_label), run_time=1.5)
        self.wait(0.5)
        self.play(FadeOut(target_label), ref_dots.animate.set_opacity(0.18), run_time=0.8)

        # --- initialize random noise point cloud (t = T) ---
        step_tracker = ValueTracker(0)  # index into trajectory array, 0=noise .. T=data

        dots = VGroup(*[
            Dot(to_manim(trajectory[0, i]), radius=0.07, color=colors[i], fill_opacity=0.9)
            for i in range(n_points)
        ])

        traces = VGroup(*[
            TracedPath(
                dots[i].get_center,
                stroke_color=colors[i],
                stroke_width=3,
                stroke_opacity=[0, 0.85],
                dissipating_time=0.8,
            )
            for i in range(n_points)
        ])

        def update_dots(group):
            step = step_tracker.get_value()
            i0 = int(np.floor(step))
            i1 = min(i0 + 1, T)
            frac = step - i0
            pos = trajectory[i0] * (1 - frac) + trajectory[i1] * frac
            for i, dot in enumerate(group):
                dot.move_to(to_manim(pos[i]))

        dots.add_updater(update_dots)

        t_label = always_redraw(
            lambda: Text(
                f"t = {T - int(round(step_tracker.get_value()))}",
                font_size=28,
            ).to_edge(RIGHT, buff=0.8).shift(UP * 2.7)
        )
        state_label = always_redraw(
            lambda: Text(
                "pure Gaussian noise" if step_tracker.get_value() < 1
                else ("generated sample" if step_tracker.get_value() > T - 1 else "denoising..."),
                font_size=22,
                color=YELLOW,
            ).next_to(t_label, DOWN).align_to(t_label, RIGHT)
        )

        self.play(FadeIn(dots, scale=0.6), FadeIn(t_label), FadeIn(state_label), run_time=1.0)
        self.add(traces)
        self.wait(0.6)

        self.play(
            step_tracker.animate.set_value(T),
            run_time=10.0,
            rate_func=rate_functions.ease_in_out_sine,
        )
        self.wait(0.4)

        dots.clear_updaters()
        self.play(ref_dots.animate.set_opacity(0.6), run_time=1.0)

        result_label = Text("Generated points now lie on the learned spiral", font_size=26).next_to(title, DOWN)
        self.play(FadeIn(result_label))
        self.wait(2.0)


class ReverseDiffusion(_ReverseDiffusionScene):
    TRAJECTORY_FILE = "trajectory.npy"
    METHOD_LABEL = "DDPM: stochastic, noise injected every step"
    METHOD_COLOR = BLUE_B


class ReverseDiffusionDeterministic(_ReverseDiffusionScene):
    TRAJECTORY_FILE = "trajectory_deterministic.npy"
    METHOD_LABEL = "DDIM (η=0): deterministic, no injected noise"
    METHOD_COLOR = GREEN_B
