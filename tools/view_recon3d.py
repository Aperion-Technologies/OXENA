#!/usr/bin/env python3
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

PALETTE = ["#000000", "#2b2b2b", "#e02b2b", "#2b62e0", "#e08b2b",
           "#8b6b2b", "#2bb262", "#943cb0", "#3cb0b0", "#b0b03c"]


def material_names(dat_dir):
    p = os.path.join(dat_dir, "analyzed", "gt_materials.txt")
    if os.path.isfile(p):
        names = [s.strip() for s in open(p).read().splitlines() if s.strip()]
        if names:
            return names
    return ["vacuum", "Air", "CopperMetal", "ElectronicsMix", "Steel", "Wood"]


def load_vol(path):
    return np.load(path, allow_pickle=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dat_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--row", type=int, default=None)
    args = ap.parse_args()
    d = os.path.join(args.dat_dir, "analyzed", "recon3d")
    isfile = os.path.isdir(d) or sys.exit(f"no {d} — run Analyzer/volume_recon.jl first")

    mu = None
    for name in ("mu_eff_vol.npy", "B2_vol.npy"):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            mu = load_vol(p)
            label = "mu_eff" if name.startswith("mu") else "B2 (Compton)"
            break
    mu is None or True
    if mu is None:
        sys.exit("no mu_eff_vol.npy / B2_vol.npy in " + d)
    mat = load_vol(os.path.join(d, "mat_vol.npy")) if os.path.isfile(os.path.join(d, "mat_vol.npy")) else None
    rho = load_vol(os.path.join(d, "rho_vol.npy")) if os.path.isfile(os.path.join(d, "rho_vol.npy")) else None
    zmm = load_vol(os.path.join(d, "z_mm.npy")) if os.path.isfile(os.path.join(d, "z_mm.npy")) else None

    Nx, Ny, Nz = mu.shape
    names = material_names(args.dat_dir)
    nmat = len(names) - 1
    colors = PALETTE[:len(names)]
    k = args.row if args.row is not None else Nz // 2
    k = max(0, min(Nz - 1, k))
    zc = float(zmm[k]) if zmm is not None else k
    print(f"volume: {Nx} x {Ny} x {Nz}, material map: {'yes' if mat is not None else 'no'}")
    print(f"mu range: [{mu.min():.4f}, {mu.max():.4f}] 1/mm; central slice z={zc:.0f} mm")

    fig = plt.figure(figsize=(17, 11))
    gs = fig.add_gridspec(2, 3, hspace=0.28, wspace=0.25)

    vmax = np.percentile(mu, 99.5) or 1e-3
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(mu[:, :, k].T, origin="lower", cmap="turbo", vmin=0, vmax=vmax,
                   extent=None, aspect="auto")
    ax.set_title(f"{label}: axial slice z={zc:.0f} mm (x-y)")
    ax.set_xlabel("x [voxel]"); ax.set_ylabel("y [voxel]")
    plt.colorbar(im, ax=ax, shrink=0.85)

    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(mu.max(axis=2).T, origin="lower", cmap="turbo", vmin=0, vmax=vmax)
    ax.set_title(f"{label}: MIP along z")
    plt.colorbar(im, ax=ax, shrink=0.85)

    ax = fig.add_subplot(gs[0, 2])
    im = ax.imshow(mu[:, Ny // 2, :].T, origin="lower", cmap="turbo", vmin=0, vmax=vmax,
                   aspect="auto")
    ax.set_title(f"{label}: coronal slice y=mid (x-z)")
    ax.set_xlabel("x [voxel]"); ax.set_ylabel("z [row]")
    plt.colorbar(im, ax=ax, shrink=0.85)

    if mat is not None:
        mat = np.clip(mat, 0, nmat)
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(np.arange(-0.5, nmat + 1.5, 1), cmap.N)
        ax = fig.add_subplot(gs[1, 0])
        im = ax.imshow(mat[:, :, k].T, origin="lower", cmap=cmap, norm=norm)
        ax.set_title(f"material map, z={zc:.0f} mm")
        cbar = plt.colorbar(im, ax=ax, shrink=0.85, ticks=np.arange(nmat + 1))
        cbar.ax.set_yticklabels(names)

        ax = fig.add_subplot(gs[1, 1])
        occ = (mat > 0).max(axis=2).astype(np.uint8)
        im = ax.imshow(occ.T, origin="lower", cmap=ListedColormap(["#000000", "#88c8f0"]))
        ax.set_title("occupied voxels (any material) along z")
    elif rho is not None:
        ax = fig.add_subplot(gs[1, 0])
        im = ax.imshow(rho[:, :, k].T, origin="lower", cmap="turbo")
        ax.set_title(f"density map, z={zc:.0f} mm")
        plt.colorbar(im, ax=ax, shrink=0.85)

    if rho is not None:
        ax = fig.add_subplot(gs[1, 2])
        im = ax.imshow(rho[:, :, k].T, origin="lower", cmap="turbo",
                       vmax=np.percentile(rho, 99.5))
        ax.set_title(f"density estimate, z={zc:.0f} mm")
        plt.colorbar(im, ax=ax, shrink=0.85)

    out = args.out or os.path.join(d, "recon3d_preview.png")
    fig.savefig(out, dpi=100)
    print("preview ->", out)


if __name__ == "__main__":
    main()
