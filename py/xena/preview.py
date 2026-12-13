import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .dataset import TAG_NAMES, XenaDataset


def preview(path, out_dir=None):
    ds = XenaDataset(path)
    out_dir = out_dir or ds.path.parent
    y = ds.y

    fig, ax = plt.subplots(figsize=(7, 4))
    sino = y.sum(axis=(1, 3, 4))
    im = ax.imshow(sino, aspect="auto", cmap="magma")
    ax.set_xlabel("u (pixel)")
    ax.set_ylabel("view (theta)")
    ax.set_title("sinogram: total counts")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/preview_sinogram.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, tag in zip(axes, ["primary", "scatter", "brems", "total"]):
        img = ds.image(0, tag=tag).astype(float)
        vmax = max(img.max(), 1)
        ax.imshow(img, cmap="viridis", vmax=vmax)
        ax.set_title(f"view 0: {tag}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/preview_view0_tags.png", dpi=140)
    plt.close(fig)

    hits = ds.hits
    if hits is not None and hits.size:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(hits["e_true"], bins=200, range=(0, 130), histtype="step",
                label="true E", color="C0")
        ax.hist(hits["e_smeared"], bins=200, range=(0, 130), histtype="step",
                label="smeared E", color="C1")
        for e in ds.meta["bin_edges_keV"]:
            ax.axvline(e, color="k", lw=0.5, alpha=0.5)
        ax.set_xlabel("energy (keV)")
        ax.set_yscale("log")
        ax.set_title("detected spectrum (hits, all views)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{out_dir}/preview_spectrum.png", dpi=140)
        plt.close(fig)

    if "gt" in ds.h5 and "sinogram_line_integral" in ds.gt:
        n_bins = y.shape[3]
        nb = min(n_bins, 3)
        fig, axes = plt.subplots(nb, 2, figsize=(10, 3.2 * nb), squeeze=False)
        sino_gt = ds.gt["sinogram_line_integral"][...]
        for b in range(nb):
            yb = ds.y_tag("primary").sum(axis=1)[..., b].astype(float)
            i0b = ds.i0[..., b, 0].astype(float)
            att = -np.log(np.maximum(yb, 0.5) / np.maximum(i0b.sum(axis=0), 1e-9))
            axes[b][0].imshow(att, aspect="auto", cmap="gray")
            axes[b][0].set_title(f"-ln(y/I0) primary, bin {b}")
            axes[b][1].imshow(sino_gt[..., b], aspect="auto", cmap="gray")
            axes[b][1].set_title(f"GT line integrals, bin {b}")
        fig.tight_layout()
        fig.savefig(f"{out_dir}/preview_validation.png", dpi=140)
        plt.close(fig)

    if "gt" in ds.h5 and "density_g_cm3" in ds.gt:
        dens = ds.gt["density_g_cm3"][...]
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(dens[dens.shape[0] // 2], cmap="cividis")
        ax.set_title("GT density, central z-slice (g/cm^3)")
        fig.tight_layout()
        fig.savefig(f"{out_dir}/preview_gt_density.png", dpi=140)
        plt.close(fig)

    ds.close()
    return [f"{out_dir}/preview_{x}.png" for x in
            ["sinogram", "view0_tags", "spectrum", "validation", "gt_density"]]


def validate(path):
    ds = XenaDataset(path)
    out = {}
    if "gt" not in ds.h5 or "sinogram_line_integral" not in ds.gt:
        ds.close()
        return out

    y_tot = ds.y_tag("primary").sum(axis=1).sum(axis=-1).astype(float)
    i0_tot = ds.i0[..., 0].sum(axis=(0, 2)).astype(float)
    att = -np.log(np.maximum(y_tot, 0.5) / np.maximum(i0_tot, 1e-9))

    if "line_integral_polychromatic" in ds.gt:
        poly = ds.gt["line_integral_polychromatic"][...]
        mask = poly > 0.05 * max(poly.max(), 1e-9)
        if mask.sum() >= 5:
            a, g = att[mask], poly[mask]
            out["polychromatic"] = {
                "corr": float(np.corrcoef(a, g)[0, 1]),
                "mean_rel_err": float(np.mean(np.abs(a - g)) / max(np.mean(np.abs(g)), 1e-9)),
            }

    gt = ds.gt["sinogram_line_integral"][...]
    n_bins = gt.shape[-1]
    for b in range(n_bins):
        yb = ds.y_tag("primary").sum(axis=1)[..., b].astype(float)
        i0b = ds.i0[..., b, 0].astype(float)
        i0m = np.maximum(i0b.sum(axis=0), 1e-9)
        attb = -np.log(np.maximum(yb, 0.5) / i0m)
        g = gt[..., b]
        mask = g > 0.05 * g.max() if g.max() > 0 else np.zeros_like(g, bool)
        if mask.sum() < 5:
            continue
        a, gg = attb[mask], g[mask]
        corr = float(np.corrcoef(a, gg)[0, 1])
        rel = float(np.mean(np.abs(a - gg)) / max(np.mean(np.abs(gg)), 1e-9))
        out[f"bin_{b}"] = {"corr": corr, "mean_rel_err": rel}
    ds.close()
    return out
