#!/usr/bin/env python3
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xenaio import load_config, out_dir_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = args.outdir or out_dir_of(cfg, args.config)
    ds = np.load(os.path.join(out, "dataset.npz"))
    y = ds["y"].astype(float)
    V, nu, nv, nb = y.shape
    nb_ = min(nb, 4)
    cols = nb_ + 1

    fig, axes = plt.subplots(3, cols, figsize=(3.2 * cols, 9.6))

    mid = V // 2
    axes[0, 0].imshow(y[0].sum(-1), cmap="gray")
    axes[0, 0].set_title(f"view 0 (all bins), sum={int(y[0].sum())}")
    for b in range(nb_):
        axes[0, b + 1].imshow(y[0, :, :, b], cmap="gray")
        axes[0, b + 1].set_title(f"view 0, bin {b}\n[{ds['bin_edges_keV'][b]:.0f}"
                                 f"–{ds['bin_edges_keV'][b+1]:.0f} keV]")
    axes[1, 0].imshow(y[mid].sum(-1), cmap="gray")
    axes[1, 0].set_title(f"view {mid} (all bins)")
    for j, name in enumerate(["primary", "scatter", "fluor", "brems"][:nb_]):
        axes[1, j + 1].imshow(ds[f"y_{name}"][mid].sum(-1), cmap="inferno")
        axes[1, j + 1].set_title(f"view {mid}: {name}")
    sino = y[:, :, nv // 2, :].sum(-1)
    axes[2, 0].imshow(sino, cmap="gray", aspect="auto")
    axes[2, 0].set_title("sinogram (central row)")
    axes[2, 1].imshow(ds["I0"].sum(-1), cmap="gray")
    axes[2, 1].set_title(f"flat field I0 (sum bins)")
    axes[2, 2].imshow(ds["dark"], cmap="gray")
    axes[2, 2].set_title("dark frame")
    centers = 0.5 * (ds["bin_edges_keV"][:-1] + ds["bin_edges_keV"][1:])
    ip = np.array([ds[f"ideal_{c}"].sum() for c in
                   ["primary", "scatter", "brems", "fluor", "other"]])
    axes[2, 3].bar(np.arange(nb), ds["I0_bin"], alpha=.4, label="I0 (flat)")
    axes[2, 3].bar(np.arange(nb), ds["ideal_primary"].sum(axis=(0, 1, 2)), alpha=.6, label="ideal primary")
    axes[2, 3].bar(np.arange(nb), ds["ideal_scatter"].sum(axis=(0, 1, 2)), alpha=.6, label="ideal scatter")
    axes[2, 3].set_xticks(np.arange(nb))
    axes[2, 3].set_xticklabels([f"{c:.0f}" for c in centers])
    axes[2, 3].set_title("incident spectra per bin")
    axes[2, 3].legend(fontsize=7)

    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])

    path = os.path.join(out, "preview.png")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"preview: {path}")

    gt_path = os.path.join(out, "gt.npz")
    if not os.path.exists(gt_path):
        return
    gt = np.load(gt_path)
    T = gt["T_bin"]
    ideal_p = ds["ideal_primary"].astype(float)
    ideal_s = ds["ideal_scatter"].astype(float)
    I0 = ds["I0_ideal"].astype(float)
    print("MC vs analytic (per view, detector-summed per bin):")
    print(f"  {'view':>4s} " + " ".join(f"{'bin' + str(b):>10s}" for b in range(T.shape[-1])))
    for v in range(0, T.shape[0]):
        row = []
        for b in range(T.shape[-1]):
            i0 = I0[..., b].sum()
            if i0 < 30:
                row.append(f"{'n/a':>10s}")
                continue
            t_mc = ideal_p[v, ..., b].sum() / i0
            t_gt = T[v, ..., b].mean()
            s_fr = ideal_s[v, ..., b].sum() / max(ideal_p[v, ..., b].sum() + ideal_s[v, ..., b].sum(), 1)
            if t_mc > 1e-4 and t_gt > 1e-4:
                row.append(f"{t_mc / t_gt:10.3f}")
            else:
                row.append(f"{'~0':>10s}")
        print(f"  {v:4d} " + " ".join(row))
    print("  (ratio ~1.0 = MC matches analytic; slight <1 expected from "
          "coherent-scatter tagging; scatter fraction printed below)")
    sf = ideal_s.sum() / max(ideal_p.sum() + ideal_s.sum(), 1)
    print(f"  total scatter fraction (ideal, all bins): {sf:.3%}")


if __name__ == "__main__":
    main()
