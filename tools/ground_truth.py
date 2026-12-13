#!/usr/bin/env python3
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xenaio import load_config, view_angles, out_dir_of, spectrum_grid
import xcom


def build_grid(cfg, gt):
    vox = gt["voxel_mm"]
    R = [0.0, 0.0, 0.0]
    for p in cfg["phantom"]:
        hx, hy, hz = 0., 0., 0.
        if p["type"] == "box":
            hx, hy, hz = p["half_mm"]
        elif p["type"] == "sphere":
            hx = hy = hz = p["radius_mm"]
        elif p["type"] in ("cyl", "tube"):
            hx = hy = p["radius_mm"]; hz = p["halfz_mm"]
        R[0] = max(R[0], abs(p["pos_mm"][0]) + hx)
        R[1] = max(R[1], abs(p["pos_mm"][1]) + hy)
        R[2] = max(R[2], abs(p["pos_mm"][2]) + hz)
    margin = 10 * vox
    axes = []
    for r in R:
        n = int(np.ceil((2 * (r + margin)) / vox))
        if n % 2:
            n += 1
        axes.append((np.arange(n) - n / 2 + 0.5) * vox)
    return axes


def rasterize(cfg, gt, axes):
    axes_x, axes_y, axes_z = axes
    nx, ny, nz = len(axes_x), len(axes_y), len(axes_z)

    mats = sorted({p["material"] for p in cfg["phantom"]})
    mat_idx = np.zeros((nx, ny, nz), np.uint8)
    rho = np.zeros((nx, ny, nz), np.float32)

    SLAB = 64
    for p in cfg["phantom"]:
        mi = mats.index(p["material"]) + 1
        d = float(cfg["materials"][p["material"]]["density_g_cm3"])
        x, y, z = p["pos_mm"]
        rot = np.deg2rad(p.get("rot_z_deg", 0.0))
        ca, sa = np.cos(rot), np.sin(rot)
        dx = axes_x - x
        dy = axes_y - y
        xr = ca * dx[:, None] + sa * dy[None, :]
        yr = -sa * dx[:, None] + ca * dy[None, :]
        for z0 in range(0, nz, SLAB):
            z1 = min(z0 + SLAB, nz)
            dz = np.abs(axes_z[z0:z1] - z)
            if p["type"] == "box":
                hx, hy, hz = p["half_mm"]
                inside = ((np.abs(dx) <= hx)[:, None, None]
                          & (np.abs(dy) <= hy)[None, :, None]
                          & (dz <= hz)[None, None, :])
            elif p["type"] == "sphere":
                r = p["radius_mm"]
                r2 = (dx * dx)[:, None, None] + (dy * dy)[None, :, None] \
                     + (dz * dz)[None, None, :]
                inside = r2 <= r * r
            elif p["type"] == "cyl":
                r, hz = p["radius_mm"], p["halfz_mm"]
                inside = ((xr ** 2 + yr ** 2 <= r * r)[:, :, None]
                          & (dz <= hz)[None, None, :])
            elif p["type"] == "tube":
                ri, ro, hz = p["rmin_mm"], p["radius_mm"], p["halfz_mm"]
                d2 = xr ** 2 + yr ** 2
                inside = ((d2 >= ri * ri) & (d2 <= ro * ro))[:, :, None] \
                         & (dz <= hz)[None, None, :]
            else:
                raise ValueError(p["type"])
            mat_idx[:, :, z0:z1][inside] = mi
            rho[:, :, z0:z1][inside] = d
    return rho, mat_idx, mats


def ray_pixels(cfg, d):
    nu, nv, pitch = d["nu"], d["nv"], d["pitch_mm"]
    u = (np.arange(nu) - (nu - 1) / 2) * pitch
    v = (np.arange(nv) - (nv - 1) / 2) * pitch
    uu, vv = np.meshgrid(u, v, indexing="ij")
    x_face = cfg["sdd_mm"] - cfg["sod_mm"] - d["thickness_mm"] / 2.0
    pix = np.stack([np.full_like(uu, x_face), uu, vv], axis=-1).reshape(-1, 3)
    return pix


def rot_z(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = args.outdir or out_dir_of(cfg, args.config)
    d = cfg["detector"]
    gt = cfg.get("ground_truth", {})
    angles = view_angles(cfg)
    V = len(angles)

    axes = build_grid(cfg, gt)
    rho, mat_idx, mats = rasterize(cfg, gt, axes)
    axes_x, axes_y, axes_z = axes
    nx, ny, nz = rho.shape
    vox = gt["voxel_mm"]
    halfx, halfy, halfz = nx * vox / 2, ny * vox / 2, nz * vox / 2
    print(f"grid: {nx}x{ny}x{nz} @ {vox} mm, materials: {['vacuum'] + mats}")

    se, sw = spectrum_grid(cfg)
    edges = np.asarray(cfg["bins_keV"], float)
    nb = len(edges) - 1
    bin_E, bin_W = [], []
    for b in range(nb):
        lo, hi = edges[b], edges[b + 1]
        m = (se >= lo) & (se < hi)
        if m.sum() >= 2:
            bin_E.append(se[m])
            bin_W.append(sw[m] / sw[m].sum())
        else:
            mid = 0.5 * (lo + hi)
            bin_E.append(np.array([mid]))
            bin_W.append(np.array([1.0]))

    allE = np.unique(np.concatenate(bin_E))
    mu_tab = np.zeros((len(mats) + 1, len(allE)))
    for i, mname in enumerate(mats):
        formula = cfg["materials"][mname]["formula"]
        mu_tab[i + 1] = xcom.mu_over_rho(formula, allE)
    print(f"mu/rho from {xcom.provider()}: {len(allE)} energies, "
          f"{[f'{e:.0f}' for e in (allE[0], allE[len(allE)//2], allE[-1])]} keV ...")

    pix = ray_pixels(cfg, d)
    src = np.array([-cfg["sod_mm"], 0., 0.])
    P = pix.shape[0]
    nmat = len(mats) + 1
    Lm = np.zeros((V, P, nmat), np.float32)
    nsamp = gt.get("samples_per_ray", 300)

    half = (halfx, halfy, halfz)
    ts = np.linspace(0, 1, nsamp)
    CH = max(256, int(4.0e6 / nsamp))
    for vi, th in enumerate(angles):
        Rinv = rot_z(-th)
        s = Rinv @ src
        p = pix @ Rinv.T
        dirv = p - s
        seg_cm = np.linalg.norm(dirv, axis=1) / 10.0
        for c0 in range(0, P, CH):
            c1 = min(c0 + CH, P)
            sel = np.nonzero(seg_cm[c0:c1] > 1e-9)[0] + c0
            if sel.size == 0:
                continue
            dvec = dirv[sel]
            tlo = np.zeros(sel.size)
            thi = np.ones(sel.size)
            for ax, half_ax in enumerate((halfx, halfy, halfz)):
                d_ax = dvec[:, ax]
                with np.errstate(divide="ignore", invalid="ignore"):
                    t1 = (-half_ax - s[ax]) / d_ax
                    t2 = (half_ax - s[ax]) / d_ax
                lo = np.minimum(t1, t2)
                hi = np.maximum(t1, t2)
                par = np.abs(d_ax) < 1e-12
                inside_slab = abs(s[ax]) <= half_ax
                lo = np.where(par & inside_slab, -np.inf, lo)
                hi = np.where(par & inside_slab, +np.inf, hi)
                lo = np.where(par & ~inside_slab, +np.inf, lo)
                hi = np.where(par & ~inside_slab, -np.inf, hi)
                tlo = np.maximum(tlo, lo)
                thi = np.minimum(thi, hi)
            okin = thi > tlo
            if not okin.any():
                continue
            idx = sel[okin]
            dvec = dvec[okin]
            tlok, thik = tlo[okin], thi[okin]
            tmat = tlok[None, :] + (thik - tlok)[None, :] * ts[:, None]
            pts = s[None, None, :] + dvec[None, :, :] * tmat[:, :, None]
            ix = np.clip(((pts[..., 0] + halfx) / vox).astype(np.int64), 0, nx - 1)
            iy = np.clip(((pts[..., 1] + halfy) / vox).astype(np.int64), 0, ny - 1)
            iz = np.clip(((pts[..., 2] + halfz) / vox).astype(np.int64), 0, nz - 1)
            mids = mat_idx[ix, iy, iz]
            inb = ((np.abs(pts[..., 0]) <= halfx)
                   & (np.abs(pts[..., 1]) <= halfy)
                   & (np.abs(pts[..., 2]) <= halfz))
            mids[~inb] = 0
            dl_px = ((thik - tlok) * np.linalg.norm(dvec, axis=1) / 10.0 / nsamp)[None, :]
            for m in range(1, nmat):
                lens = ((mids == m) * dl_px).sum(axis=0)
                Lm[vi, idx, m] = lens
        if (vi + 1) % max(1, V // 10) == 0 or vi == V - 1:
            print(f"  views {vi + 1}/{V} done")

    dens = np.zeros(nmat)
    for i, mname in enumerate(mats):
        dens[i + 1] = cfg["materials"][mname]["density_g_cm3"]

    Lbin = np.zeros((V, P, nb), np.float32)
    Tbin = np.zeros((V, P, nb), np.float32)
    for vi in range(V):
        for b in range(nb):
            Es, Ws = bin_E[b], bin_W[b]
            ei = np.searchsorted(allE, Es)
            mur = mu_tab[:, ei] * dens[:, None]
            L = np.einsum("pm,ms->ps", Lm[vi].astype(np.float64), mur)
            T = (Ws[None, :] * np.exp(-L)).sum(axis=1)
            Tbin[vi, :, b] = T
            with np.errstate(divide="ignore", invalid="ignore"):
                Lb = -np.log(np.where(T > 0, T, 1e-12))
            Lbin[vi, :, b] = np.minimum(Lb, 27.6)

    shape = (V, d["nu"], d["nv"], nb)
    I0_bin = np.array([w.sum() if len(bin_E[b]) > 1 else float(bin_W[b][0]) for b, w in enumerate(bin_W)])
    frac = np.zeros(nb)
    for b in range(nb):
        lo, hi = edges[b], edges[b + 1]
        m = (se >= lo) & (se < hi)
        frac[b] = sw[m].sum()
    if frac.sum() > 0:
        frac /= frac.sum()

    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "gt.npz")
    np.savez_compressed(
        path,
        rho_grid=rho, mat_grid=mat_idx, material_names=np.array(["vacuum"] + mats),
        energies_keV=allE, mu_over_rho=mu_tab, densities=dens,
        voxel_mm=vox, grid_mm=[nx * vox, ny * vox, nz * vox],
        L_bin=Lbin.reshape(shape), T_bin=Tbin.reshape(shape),
        I0_spectrum_frac=frac, bin_edges_keV=edges,
        L_material=Lm.reshape(V, d["nu"], d["nv"], nmat),
    )
    print(f"ground truth: {path}")
    print(f"  T_bin range [{Tbin.min():.3g}, {Tbin.max():.3g}], "
          f"spectrum fraction per bin: {np.round(frac, 3).tolist()}")


if __name__ == "__main__":
    main()
