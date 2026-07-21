"""nGPT's normalized residual update is a retraction, not a geodesic step, and it equals
the geodesic only at three exact values of its step size.

nGPT (Loshchilov et al. 2024) replaces the residual with a normalized interpolation of the
hidden state toward a block output, `h <- Norm(h + alpha (h_A - h))`, with both `h` and
`h_A` unit vectors and `alpha` a learnable step size the paper calls an eigen learning
rate. This is normalized linear interpolation (NLERP): the chord `h + alpha (h_A - h)` is
projected back to the sphere.

The true geodesic step of size `alpha` between two unit vectors is SLERP, which moves the
angle exactly `alpha * theta` where `theta = angle(h, h_A)`. For a scalar `alpha`, NLERP
stays in the plane `span{h, h_A}` and moves a geodesic angle

    phi(alpha, theta) = arccos( ((1 - alpha) + alpha cos theta)
                                / sqrt((1 - alpha)^2 + alpha^2 + 2 alpha (1 - alpha) cos theta) ).

The gap `G(alpha, theta) = alpha theta - phi(alpha, theta)` has an exact rigid structure:

- Triple zero: `G = 0` exactly at `alpha in {0, 1/2, 1}`.
- Odd symmetry about `1/2`: `G(1 - alpha, theta) = -G(alpha, theta)`.
- The `alpha = 1/2` identity: the chord midpoint normalizes onto the geodesic bisector, so
  `phi(1/2, theta) = theta/2` exactly for all `theta`. Iterating the update toward a fixed
  target halves the angle exactly every block.
- Small-angle law: `max_alpha |G| ~ theta^3`; the retraction agrees with the geodesic to
  second order and departs only at third order (curvature times step).

That NLERP differs from SLERP is classical in graphics; the exact triple-zero structure,
the `alpha = 1/2` exact-halving identity, and the `theta^3` law are the sharp statements.
"""
from __future__ import annotations

import math


def retraction_angle(alpha, theta):
    """Geodesic angle moved by nGPT's scalar-alpha NLERP update."""
    num = (1 - alpha) + alpha * math.cos(theta)
    den = math.sqrt((1 - alpha) ** 2 + alpha ** 2 + 2 * alpha * (1 - alpha) * math.cos(theta))
    return math.acos(max(-1.0, min(1.0, num / den)))


def slerp_angle(alpha, theta):
    """Geodesic angle moved by a true SLERP step of size alpha: exactly alpha * theta."""
    return alpha * theta


def gap(alpha, theta):
    """G(alpha, theta) = alpha theta - phi(alpha, theta), the retraction-vs-geodesic gap."""
    return slerp_angle(alpha, theta) - retraction_angle(alpha, theta)


def max_gap(theta, n=999):
    """max over alpha in (0, 1) of |G(alpha, theta)|."""
    return max(abs(gap(i / (n + 1), theta)) for i in range(1, n + 1))


if __name__ == "__main__":
    print("the gap vanishes exactly at alpha in {0, 1/2, 1} (odd about 1/2):")
    theta = math.radians(120)
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        print(f"  alpha={alpha}: gap = {math.degrees(gap(alpha, theta)):+.4f} deg")

    print("\nalpha = 1/2 halves the angle exactly for every theta:")
    for theta_deg in [30, 90, 150, 179]:
        g = math.degrees(gap(0.5, math.radians(theta_deg)))
        print(f"  theta={theta_deg}: phi(1/2) - theta/2 = {g:.2e} deg")

    print("\nmax gap grows with the block angle theta:")
    for theta_deg in [45, 90, 135, 170]:
        print(f"  theta={theta_deg}: max_alpha |gap| = {math.degrees(max_gap(math.radians(theta_deg))):.2f} deg")

    print("\nsmall-angle: max |gap| ~ theta^3 (halving theta scales the gap by 8):")
    prev = None
    for theta_deg in [40, 20, 10, 5]:
        m = math.degrees(max_gap(math.radians(theta_deg)))
        ratio = f"{prev/m:.2f}" if prev else "-"
        prev = m
        print(f"  theta={theta_deg}: max |gap| {m:.3e} deg  ratio {ratio}")
