"""Real Ambisonic harmonics for unit Cartesian directions in a right-handed SH frame."""

import math

import numpy as np
from scipy.special import lpmv


def beam_matrix(directions, order=5, normalization="N3D"):
    """Return (..., (order+1)**2) weights to multiply ACN channels by.

    ACN index is n(n+1)+m. With no Condon–Shortley phase, order 1 in SN3D
    is [1, y, z, x]. N3D is orthonormal for the spherical measure dOmega/(4*pi)
    and SN3D divides degree n by sqrt(2*n+1). Both conventions have Y00 = 1.
    """
    if not isinstance(order, (int, np.integer)) or not 0 <= order <= 5:
        raise ValueError("SH order must be an integer from 0 through 5")
    if normalization not in ("N3D", "SN3D"):
        raise ValueError("Use N3D or SN3D")
    xyz = np.asarray(directions, dtype=np.float64)
    if xyz.ndim < 1 or xyz.shape[-1] != 3 or not np.allclose(
        np.linalg.norm(xyz, axis=-1), 1.0, atol=1e-6, rtol=0.0
    ):
        raise ValueError("Directions must be unit Cartesian vectors with final dimension 3")

    x, y, z = np.moveaxis(xyz, -1, 0)
    azimuth = np.arctan2(y, x)
    z = z.clip(-1.0, 1.0)
    weights = np.empty(xyz.shape[:-1] + ((order + 1) ** 2,), dtype=np.float64)
    for n in range(order + 1):
        degree_scale = math.sqrt(2 * n + 1) if normalization == "N3D" else 1.0
        for m in range(n + 1):
            scale = math.sqrt((2 if m else 1) * math.factorial(n - m) / math.factorial(n + m))
            radial = degree_scale * scale * (-1) ** m * lpmv(m, n, z)
            index = n * (n + 1)
            weights[..., index + m] = radial * np.cos(m * azimuth)
            if m:
                weights[..., index - m] = radial * np.sin(m * azimuth)
    return weights


def verify():
    # Gauss–Legendre in sin(elevation) and uniform azimuth, with area weights.
    z, w = np.polynomial.legendre.leggauss(96)
    azimuth = np.arange(192) * (2 * np.pi / 192)
    radius = np.sqrt(1.0 - z[:, None] ** 2)
    directions = np.stack((radius * np.cos(azimuth), radius * np.sin(azimuth),
                           np.broadcast_to(z[:, None], (96, 192))), axis=-1)
    n3d = beam_matrix(directions).reshape(-1, 36)
    solid_angle = np.repeat(w / (2 * len(azimuth)), len(azimuth))
    gram = n3d.T @ (n3d * solid_angle[:, None])
    np.testing.assert_allclose(gram, np.eye(36), atol=1e-12, rtol=0)
    xyz = directions.reshape(-1, 3)
    sn3d = beam_matrix(xyz, normalization="SN3D")
    scale = np.repeat(np.sqrt(2 * np.arange(6) + 1), 2 * np.arange(6) + 1)
    np.testing.assert_allclose(sn3d * scale, n3d, atol=1e-14, rtol=0)
    np.testing.assert_allclose(sn3d[:, 1:4], xyz[:, [1, 2, 0]], atol=1e-14, rtol=0)
    return {"grid_directions": len(xyz), "max_n3d_gram_error": float(abs(gram - np.eye(36)).max())}


if __name__ == "__main__":
    import json

    print(json.dumps(verify(), indent=2))
