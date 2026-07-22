"""Tests for the nGPT retraction-versus-geodesic geometry."""
import math

import torch

from geodesic import gap, max_gap, retraction_angle, slerp_angle
from offplane import contraction_ratio, normalize, off_plane_norm

torch.set_default_dtype(torch.float64)


def test_gap_is_zero_at_triple_points():
    for theta_deg in [30, 90, 150]:
        theta = math.radians(theta_deg)
        for alpha in [0.0, 0.5, 1.0]:
            assert abs(gap(alpha, theta)) < 1e-12  # exact geodesic at 0, 1/2, 1


def test_gap_is_odd_about_one_half():
    theta = math.radians(120)
    for alpha in [0.1, 0.3, 0.45]:
        assert abs(gap(1 - alpha, theta) + gap(alpha, theta)) < 1e-12


def test_half_alpha_halves_the_angle_exactly():
    for theta_deg in [30, 90, 150, 179]:
        theta = math.radians(theta_deg)
        assert abs(retraction_angle(0.5, theta) - theta / 2) < 1e-12


def test_gap_nonzero_off_the_triple_points():
    theta = math.radians(90)
    assert abs(gap(0.25, theta)) > math.radians(1.0)  # a real several-degree gap


def test_small_angle_gap_scales_like_theta_cubed():
    m1 = max_gap(math.radians(20))
    m2 = max_gap(math.radians(10))
    assert abs(m1 / m2 - 8.0) < 0.2  # halving theta scales the gap by ~8


def test_slerp_reference_is_alpha_theta():
    assert abs(slerp_angle(0.3, 1.2) - 0.36) < 1e-12


def test_per_dimension_alpha_leaves_the_plane():
    torch.manual_seed(0)
    d = 1024
    h = normalize(torch.randn(d))
    h_A = normalize(torch.randn(d))
    a = torch.randn(d) * 0.1 + 0.3
    assert off_plane_norm(h, h_A, a) > 0.1          # per-dim: substantial off-plane mass
    assert off_plane_norm(h, h_A, a.mean()) < 1e-12  # scalar: stays in the plane


def test_contraction_rate_is_one_minus_alpha():
    torch.manual_seed(0)
    d = 512
    h = normalize(torch.randn(d))
    perp = normalize(torch.randn(d) - (torch.randn(d) @ h) * h)
    h_A = normalize(h + 0.03 * perp)   # small initial angle: asymptotic rate is clean
    for alpha in [0.1, 0.3, 0.5]:
        r = contraction_ratio(h, h_A, alpha)
        assert abs(r[3] - (1 - alpha)) < 2e-3


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
