import numpy as np


def dark_frame(shape, n_bins, dark_rate_per_s, read_noise_counts,
               exposure_time_s, rng):
    lam = dark_rate_per_s * exposure_time_s
    dark = np.zeros(tuple(shape) + (n_bins,), dtype=np.float32)
    if lam > 0:
        dark[..., 0] = rng.poisson(lam, size=shape)
    if read_noise_counts > 0:
        dark[..., 0] += np.maximum(
            0, rng.normal(0, read_noise_counts, size=shape)).astype(np.float32)
    return dark


def realize(y_mc, i0_mc, n_primaries, exposure_time_s, source_rate_per_s,
            dark=None, rng=None):
    rng = rng or np.random.default_rng()
    scale = source_rate_per_s * exposure_time_s / max(1, n_primaries)
    y = rng.poisson(np.maximum(y_mc, 0) * scale).astype(np.float32)
    i0 = rng.poisson(np.maximum(i0_mc, 0) * scale).astype(np.float32)
    if dark is not None:
        y = y + rng.poisson(dark).astype(np.float32)
        i0 = i0 + rng.poisson(dark).astype(np.float32)
    return y, i0


def psf_blur(arr, sigma_px, axes=(-2, -1)):
    if sigma_px <= 0:
        return arr.astype(np.float32)
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(arr.astype(np.float32), sigma=(0,) * (arr.ndim - 2) + (sigma_px, sigma_px))
