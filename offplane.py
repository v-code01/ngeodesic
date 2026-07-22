"""With its real per-dimension step size, nGPT's update is not even a spherical
interpolation: it leaves the geodesic plane entirely.

The paper's `alpha` is per-dimension, a diagonal variable metric, not a scalar. The
update is `h <- Norm(h + alpha (.) (h_A - h))` with `alpha in R^d` and elementwise
product. A scalar step stays in the plane `span{h, h_A}` and is at worst a mis-angled
retraction (geodesic.py). A diagonal step does not: `alpha (.) (h_A - h)` is not a scalar
multiple of `h_A - h`, so the moved point has a component orthogonal to the plane. The
off-plane mass is a direct measure of the diagonal anisotropy, and it is not small: for a
typical eigen learning rate it is about a fifth of a unit vector.

So the residual of nGPT is best read as a diagonal-metric retraction, not a SLERP or any
geodesic interpolation between `h` and `h_A`. This module measures the off-plane
departure and, for the scalar case, the exact per-block contraction rate `1 - alpha`
toward a fixed target.
"""
from __future__ import annotations

import math

import torch


def normalize(x):
    return x / x.norm()


def off_plane_norm(h, h_A, alpha):
    """Norm of the component of the nGPT update that lies outside span{h, h_A}."""
    h_new = normalize(h + alpha * (h_A - h))
    e1 = h
    e2 = normalize(h_A - (h_A @ h) * h)
    in_plane = (h_new @ e1) * e1 + (h_new @ e2) * e2
    return (h_new - in_plane).norm().item()


def contraction_ratio(h, h_A, alpha_scalar, steps=30):
    """Per-block ratio of the angle to a fixed target under iterated scalar-alpha updates.

    Stops before the angle underflows to zero (at alpha = 1/2 it halves each block).
    """
    ang = []
    h = h.clone()
    for _ in range(steps):
        h = normalize(h + alpha_scalar * (h_A - h))
        a = math.acos(max(-1.0, min(1.0, (h @ h_A).item())))
        if a < 1e-7:
            break
        ang.append(a)
    return [ang[i] / ang[i - 1] for i in range(1, len(ang))]


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    d = 1024

    print("per-dimension alpha leaves the geodesic plane; scalar alpha stays in it:")
    for seed in range(3):
        torch.manual_seed(seed)
        h = normalize(torch.randn(d))
        h_A = normalize(torch.randn(d))
        a = torch.randn(d) * 0.1 + 0.3            # eigen learning rate ~ N(0.3, 0.1)
        off = off_plane_norm(h, h_A, a)
        off_scalar = off_plane_norm(h, h_A, a.mean())
        print(f"  seed {seed}: per-dim off-plane {off:.3f}   scalar-alpha off-plane {off_scalar:.1e}")

    print("\nscalar-alpha iteration contracts the angle at asymptotic rate 1 - alpha:")
    torch.manual_seed(0)
    h = normalize(torch.randn(d))
    perp = normalize(torch.randn(d) - (torch.randn(d) @ h) * h)
    h_A = normalize(h + 0.03 * perp)   # start close so the small-angle rate is clean
    for alpha in [0.1, 0.3, 0.5]:
        r = contraction_ratio(h, h_A, alpha)
        print(f"  alpha={alpha}: measured ratio {r[3]:.4f}  (1 - alpha = {1-alpha:.4f})")
