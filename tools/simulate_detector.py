#!/usr/bin/env python3
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xenaio import load_config, out_dir_of


def gaussian_blur(img, sigma):
    if sigma <= 0:
        return img
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), -1, img)
    out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), -2, out)
    return out


def motion_blur(img, length):
    if length <= 0:
        return img
    k = np.ones(int(round(length))) / int(round(length))
    return np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), -1, img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = args.outdir or out_dir_of(cfg, args.config)
    ds = np.load(os.path.join(out, "dataset.npz"))
    dio = cfg.get("detector_io", {})
    rng = np.random.default_rng(args.seed)

    y = ds["y"].astype(np.float64)
    I0 = ds["I0"].astype(np.float64)
    dark = ds["dark"].astype(np.float64)
    V, nu, nv, nb = y.shape

    scale = float(dio.get("exposure_scale", 1.0))
    ym = y * scale
    if dio.get("poisson", True):
        ym = rng.poisson(ym).astype(np.float64)
        I0m = I0 * scale
    else:
        I0m = I0 * scale

    sig = float(dio.get("psf_sigma_px", 0.0))
    mot = float(dio.get("motion_blur_px", 0.0))
    if sig > 0 or mot > 0:
        for v in range(V):
            for b in range(nb):
                ym[v, :, :, b] = motion_blur(gaussian_blur(ym[v, :, :, b], sig), mot)
        for b in range(nb):
            I0m[:, :, b] = motion_blur(gaussian_blur(I0m[:, :, b], sig), mot)

    binmean = np.maximum(I0m.mean(axis=(0, 1)), 1e-6)
    I0r = np.where(I0m < 3.0, binmean[None, None, :], I0m)

    measured = ym + dark[None, :, :, None]

    read_sigma = float(dio.get("read_sigma", 0.0))
    if read_sigma > 0:
        measured = measured + rng.normal(0, read_sigma * 0.1, size=measured.shape)

    denom = np.maximum(I0r, 1e-9)
    norm = np.clip((measured - dark[None, :, :, None]) / denom, 0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(norm > 0, -np.log(norm), 27.6)

    path = os.path.join(out, "measured.npz")
    np.savez_compressed(path,
                        measured=measured.astype(np.float32),
                        normalized=norm.astype(np.float32),
                        p_minus_log=p.astype(np.float32),
                        psf_sigma_px=sig, motion_blur_px=mot,
                        exposure_scale=scale)
    print(f"measured frames: {path}  (psf={sig}px, motion={mot}px, poisson={dio.get('poisson', True)})")
    print(f"  normalized range [{norm.min():.4g}, {norm.max():.4f}]")


if __name__ == "__main__":
    main()
