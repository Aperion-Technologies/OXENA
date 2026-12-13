#!/usr/bin/env python3
import argparse
import json
import os
import sys
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xenaio import read_view


CALIBRATION = {
    "H":       (1,   -0.60,  "hydrogen-rich (water, plastic, explosives)"),
    "C":       (6,   -0.59,  "organic (wood, paper, drugs, plastic)"),
    "N":       (7,   -0.58,  "nitrogen compounds (explosives)"),
    "O":       (8,   -0.57,  "oxygen-rich (water, glass)"),
    "SiO2":    (11,  -0.47,  "mud brick, concrete, sand, glass"),
    "Al":      (13,  -0.44,  "aluminum (cans, frames, wiring)"),
    "Si":      (14,  -0.42,  "silicon (electronics, solar cells)"),
    "Ca":      (20,  -0.35,  "calcium (bone, cement)"),
    "Fe":      (26,  -0.27,  "steel (containers, weapons, vehicles)"),
    "Cu":      (29,  -0.24,  "copper (wiring, motors, cages)"),
    "Pb":      (82,  -0.12,  "lead (shielding, batteries)"),
    "U":       (92,  -0.08,  "uranium (nuclear material)"),
}


def identify_material(R, T_mean=None, tolerance=0.12):
    if np.isnan(R):
        return "unknown", 0
    if T_mean is not None:
        if T_mean > 0.98:
            return "air/empty", 0
        if T_mean > 0.9 and abs(R) < 0.05:
            return "too_thin", 0
    if abs(R) < 0.03:
        return "no_spectral_contrast", 0
    best_name, best_diff = "unknown", 999
    for name, (Z, R_ref, desc) in CALIBRATION.items():
        diff = abs(R - R_ref)
        if diff < best_diff:
            best_diff, best_name = diff, name
    if best_diff > tolerance:
        return f"mixture", best_diff
    return best_name, best_diff



def analyze(dat_dir, out_dir=None, bin_lo=1, bin_hi=3):
    files = sorted(glob.glob(os.path.join(dat_dir, "view_*.dat")))
    if not files:
        print("ERROR: no view_*.dat files")
        return None
    flat = read_view(os.path.join(dat_dir, "flat.dat"))
    views = [read_view(f) for f in files]
    V, nu, nv, nb = len(views), views[0]["nu"], views[0]["nv"], views[0]["nb"]

    y = np.stack([v["counts_total"].transpose(1, 2, 0) for v in views], axis=0)
    y0 = flat["counts_total"].transpose(1, 2, 0)
    y0 = y0 * (views[0]["n_events"] / flat["n_events"])
    flat_lo = y0[:, :, bin_lo].sum()
    flat_hi = y0[:, :, bin_hi].sum()

    if out_dir is None:
        out_dir = os.path.join(dat_dir, "analyzed", "roi_rvalue")
    os.makedirs(out_dir, exist_ok=True)
    npy_dir = os.path.join(out_dir, "all_npy")
    os.makedirs(npy_dir, exist_ok=True)

    T_views = []
    for vi, vw in enumerate(views):
        yv = vw["counts_total"].transpose(1, 2, 0)
        fv = flat["counts_total"].transpose(1, 2, 0) * (vw["n_events"] / flat["n_events"])
        Tv = yv.sum(axis=2) / np.maximum(fv.sum(axis=2), 1)
        T_views.append(Tv)
        np.save(os.path.join(npy_dir, f"T_view_{vi:03d}.npy"), Tv)
    T_avg = np.mean(T_views, axis=0)
    np.save(os.path.join(npy_dir, "T_avg.npy"), T_avg)
    att = -np.log(np.maximum(T_avg, 1e-10))
    np.save(os.path.join(npy_dir, "attenuation.npy"), att)

    object_mask = T_avg < 0.95
    wall_mask = T_avg < 0.7
    np.save(os.path.join(npy_dir, "object_mask.npy"), object_mask)
    np.save(os.path.join(npy_dir, "wall_mask.npy"), wall_mask)

    R_map = np.zeros((nu, nv))
    for u in range(nu):
        for v in range(nv):
            yl = y[:, u, v, bin_lo].sum()
            yh = y[:, u, v, bin_hi].sum()
            fl = y0[u, v, bin_lo]
            fh = y0[u, v, bin_hi]
            if yl > 0 and yh > 0 and fl > 0 and fh > 0:
                R_map[u, v] = np.log(yl / yh) - np.log(fl / fh)
    R_map = np.where(object_mask, R_map, np.nan)
    np.save(os.path.join(npy_dir, "R_map.npy"), R_map)

    def compute_R(y_sub, T_mean=None):
        yl = y_sub[..., bin_lo].sum()
        yh = y_sub[..., bin_hi].sum()
        if yl < 1 or yh < 1:
            return np.nan, 0, "N/A"
        R = np.log(yl / yh) - np.log(flat_lo / flat_hi)
        snr = abs(R) / np.sqrt(1 / max(yl, 1) + 1 / max(yh, 1))
        mat, _ = identify_material(R, T_mean)
        return R, snr, mat

    R_all, snr_all, mat_all = compute_R(y)
    y_obj = y[:, object_mask, :] if object_mask.any() else y
    R_obj, snr_obj, mat_obj = compute_R(y_obj, T_avg[object_mask].mean() if object_mask.any() else 1)
    y_wall = y[:, wall_mask, :] if wall_mask.any() else y
    R_wall, snr_wall, mat_wall = compute_R(y_wall, T_avg[wall_mask].mean() if wall_mask.any() else 1)

    grid_n = 4
    du, dv = nu // grid_n, nv // grid_n
    roi_results = []
    for gi in range(grid_n):
        for gj in range(grid_n):
            u0, u1 = gi * du, (gi + 1) * du
            v0, v1 = gj * dv, (gj + 1) * dv
            y_roi = y[:, u0:u1, v0:v1, :]
            T_roi = T_avg[u0:u1, v0:v1].mean()
            yl = y_roi[..., bin_lo].sum()
            yh = y_roi[..., bin_hi].sum()
            fl = y0[u0:u1, v0:v1, bin_lo].sum()
            fh = y0[u0:u1, v0:v1, bin_hi].sum()
            if yl > 0 and yh > 0 and fl > 0 and fh > 0:
                R_roi = np.log(yl / yh) - np.log(fl / fh)
                snr = abs(R_roi) / np.sqrt(1/max(yl,1) + 1/max(yh,1))
                mat, _ = identify_material(R_roi, T_roi)
                n_counts = int(y_roi.sum())
            else:
                R_roi, snr, mat, n_counts = np.nan, 0, "empty", 0
            roi_results.append({
                "grid": f"({gi},{gj})", "u": f"{u0}-{u1}", "v": f"{v0}-{v1}",
                "T": round(T_roi, 3), "R": round(R_roi, 4) if not np.isnan(R_roi) else None,
                "SNR": round(snr, 1) if snr > 0 else None,
                "material": mat, "counts": n_counts
            })

    v_c = nv // 2
    T_center = T_avg[nu//2 - 10:nu//2 + 10, v_c - 10:v_c + 10].mean()
    T_edge = T_avg[10:30, v_c - 10:v_c + 10].mean() if nu > 40 else T_avg[0:10, v_c].mean()

    from scipy.ndimage import uniform_filter
    T_smooth = uniform_filter(T_avg, size=7)
    T_resid = T_smooth - T_avg
    anomaly_mask = T_resid > 0.02

    results = {
        "scan_dir": dat_dir,
        "views": V, "pixels": f"{nu}x{nv}", "bins": nb,
        "bin_low": bin_lo, "bin_high": bin_hi,
        "counts_total": int(y.sum()),
        "flat_total": float(y0.sum()),
        "object_pixels": int(object_mask.sum()),
        "object_fraction": round(object_mask.mean(), 3),
        "wall_pixels": int(wall_mask.sum()),
        "R_all": {"value": round(R_all, 4), "snr": round(snr_all, 1), "material": mat_all},
        "R_object": {"value": round(R_obj, 4) if not np.isnan(R_obj) else None,
                     "snr": round(snr_obj, 1), "material": mat_obj},
        "R_wall": {"value": round(R_wall, 4) if not np.isnan(R_wall) else None,
                   "snr": round(snr_wall, 1), "material": mat_wall},
        "T_center": round(T_center, 4),
        "T_edge": round(T_edge, 4),
        "anomaly_pixels": int(anomaly_mask.sum()),
        "roi_grid": roi_results,
    }

    with open(os.path.join(out_dir, "full_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    fig, axes = plt.subplots(3, 4, figsize=(20, 14))
    fig.suptitle(f"Full Analysis: {os.path.basename(dat_dir)}\n"
                 f"T (transmission) + R-value (material) + ROI",
                 fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    im = ax.imshow(T_avg.T, cmap="gray", vmin=0, vmax=1)
    ax.set_title("T (avg)\nHIGH=air, LOW=dense", fontsize=10, fontweight="bold")
    plt.colorbar(im, ax=ax, label="T")

    ax = axes[0, 1]
    im = ax.imshow(T_views[0].T, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"T view 0 (θ={views[0]['theta_deg']:.0f}°)", fontsize=10)
    plt.colorbar(im, ax=ax, label="T")

    ax = axes[0, 2]
    T_v1 = T_views[min(1, V-1)]
    im = ax.imshow(T_v1.T, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"T view 1 (θ={views[min(1,V-1)]['theta_deg']:.0f}°)", fontsize=10)
    plt.colorbar(im, ax=ax, label="T")

    ax = axes[0, 3]
    dT = T_views[0] - T_v1
    im = ax.imshow(dT.T, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    ax.set_title("ΔT (angular structure)", fontsize=10)
    plt.colorbar(im, ax=ax, label="ΔT")

    ax = axes[1, 0]
    im = ax.imshow(att.T, cmap="hot", vmin=0, vmax=max(att.max(), 1))
    ax.set_title("−ln(T) = attenuation\nHIGH = DENSE", fontsize=10, fontweight="bold")
    plt.colorbar(im, ax=ax, label="−ln(T)")

    ax = axes[1, 1]
    im = ax.imshow(att.T, cmap="hot", vmin=0, vmax=3)
    ax.set_title("−ln(T) (clipped 0-3)\nshows structure", fontsize=10)
    plt.colorbar(im, ax=ax, label="−ln(T)")

    ax = axes[1, 2]
    R_display = np.where(object_mask, R_map, np.nan)
    im = ax.imshow(R_display.T, cmap="RdYlBu", vmin=-1.0, vmax=0.5)
    ax.set_title("R-value (object only)\nmaterial type", fontsize=10)
    plt.colorbar(im, ax=ax, label="R")

    ax = axes[1, 3]
    ax.hist(T_avg.ravel(), bins=60, color="steelblue", alpha=0.7, edgecolor="black")
    ax.axvline(0.95, color="cyan", ls="--", lw=2, label="object boundary")
    ax.axvline(0.05, color="red", ls="--", lw=2, label="thick walls")
    ax.set_xlabel("T"); ax.set_ylabel("pixels")
    ax.set_title("T distribution", fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[2, 0]
    v_c = nv // 2
    ax.plot(T_avg[:, v_c], "b-", lw=2)
    ax.set_xlabel("u (pixel)"); ax.set_ylabel("T")
    ax.set_title("T profile (z=0)", fontsize=10)
    ax.axhline(0.95, color="cyan", ls="--", alpha=0.5)
    ax.axhline(0.05, color="red", ls="--", alpha=0.5)

    ax = axes[2, 1]
    att_valid = att[object_mask]
    ax.hist(att_valid, bins=50, color="darkred", alpha=0.7, edgecolor="black")
    ax.set_xlabel("−ln(T)"); ax.set_ylabel("pixels")
    ax.set_title("Attenuation distribution\n(object only)", fontsize=10)

    ax = axes[2, 2]
    R_valid = R_map[object_mask & np.isfinite(R_map)]
    if len(R_valid) > 0:
        ax.hist(R_valid, bins=50, color="steelblue", alpha=0.7, edgecolor="black")
        for name, (Z, R, _) in sorted(CALIBRATION.items(), key=lambda x: x[1][1]):
            ax.axvline(R, color="red", ls=":", alpha=0.5)
            ax.text(R, ax.get_ylim()[1]*0.95, name, rotation=90, fontsize=6, color="red")
    ax.set_xlabel("R-value"); ax.set_ylabel("pixels")
    ax.set_title("R distribution + calibration", fontsize=10)

    ax = axes[2, 3]
    ax.axis("off")
    info = (f"RESULTS:\n\n"
            f"counts: {int(y.sum())}\n"
            f"object rays: {object_mask.sum()}/{nu*nv} ({100*object_mask.mean():.1f}%)\n\n"
            f"R (all rays):     {R_all:.3f}  → {mat_all}\n"
            f"R (object only):  {R_obj:.3f}  → {mat_obj}\n"
            f"R (walls):        {R_wall:.3f}  → {mat_wall}\n\n"
            f"T center: {T_center:.4f}\n"
            f"T edge:   {T_edge:.4f}\n\n"
            f"anomaly pixels: {anomaly_mask.sum()}\n\n"
            f"Calibration:\n")
    for name, (Z, R, desc) in sorted(CALIBRATION.items(), key=lambda x: x[1][1]):
        info += f"  {name:>4s} Z={Z:2d}  R={R:+.2f}\n"
    ax.text(0.05, 0.95, info, transform=ax.transAxes, va="top", fontsize=7,
            family="monospace", bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "T_visualization.png"), dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"ROI Analysis: {os.path.basename(dat_dir)}", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    grid_R = np.array([r["R"] if r["R"] is not None else np.nan
                       for r in roi_results]).reshape(grid_n, grid_n)
    im = ax.imshow(grid_R.T, cmap="RdYlBu", vmin=-1.0, vmax=0.5)
    ax.set_title("Per-ROI R-value (4x4)", fontsize=10)
    plt.colorbar(im, ax=ax, label="R")
    for i in range(grid_n):
        for j in range(grid_n):
            ax.text(j, i, f"{grid_R[i,j]:.3f}" if not np.isnan(grid_R[i,j]) else "N/A",
                    ha="center", va="center", fontsize=8)

    ax = axes[0, 1]
    grid_T = np.array([r["T"] for r in roi_results]).reshape(grid_n, grid_n)
    im = ax.imshow(grid_T.T, cmap="gray_r", vmin=0, vmax=1)
    ax.set_title("Per-ROI T (transmission)", fontsize=10)
    plt.colorbar(im, ax=ax, label="T")
    for i in range(grid_n):
        for j in range(grid_n):
            ax.text(j, i, f"{grid_T[i,j]:.3f}", ha="center", va="center", fontsize=8)

    ax = axes[0, 2]
    grid_mat = [r["material"] for r in roi_results]
    mat_codes = {m: i for i, m in enumerate(sorted(set(grid_mat)))}
    grid_mat_num = np.array([mat_codes[m] for m in grid_mat]).reshape(grid_n, grid_n)
    im = ax.imshow(grid_mat_num.T, cmap="tab20", interpolation="nearest")
    ax.set_title("Per-ROI material ID", fontsize=10)
    for i in range(grid_n):
        for j in range(grid_n):
            m = roi_results[i * grid_n + j]["material"]
            ax.text(j, i, m[:8], ha="center", va="center", fontsize=7)

    ax = axes[1, 0]
    zone_names = [f"({r['grid']})" for r in roi_results]
    zone_R = [r["R"] if r["R"] is not None else 0 for r in roi_results]
    zone_T = [r["T"] for r in roi_results]
    colors = ["red" if t < 0.1 else "blue" if t > 0.9 else "green" for t in zone_T]
    ax.barh(range(16), zone_R, color=colors, alpha=0.7)
    ax.set_yticks(range(16))
    ax.set_yticklabels(zone_names, fontsize=7)
    ax.axvline(-0.47, color="orange", ls="--", label="SiO2")
    ax.axvline(-0.27, color="red", ls="--", label="Fe")
    ax.set_xlabel("R-value")
    ax.set_title("R per ROI (red=object, blue=air, green=mixed)", fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.barh(range(16), zone_T, color=colors, alpha=0.7)
    ax.set_yticks(range(16))
    ax.set_yticklabels(zone_names, fontsize=7)
    ax.set_xlabel("T")
    ax.set_title("T per ROI (LOW = dense object)", fontsize=10)

    ax = axes[1, 2]
    grid_counts = np.array([r["counts"] for r in roi_results]).reshape(grid_n, grid_n)
    im = ax.imshow(np.log10(np.maximum(grid_counts, 1)).T, cmap="viridis")
    ax.set_title("Counts per ROI (log10)", fontsize=10)
    plt.colorbar(im, ax=ax, label="log10(counts)")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "roi_rvalue.png"), dpi=120)
    plt.close(fig)

    print(f"-> {out_dir}/T_visualization.png")
    print(f"-> {out_dir}/roi_rvalue.png")
    print(f"-> {out_dir}/full_results.json")
    print(f"-> {out_dir}/all_npy/ (T, R, masks)")

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dat_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bin-low", type=int, default=1)
    ap.add_argument("--bin-high", type=int, default=3)
    args = ap.parse_args()
    res = analyze(args.dat_dir, args.out, args.bin_low, args.bin_high)
    if res:
        print(f"\nSummary: {res['R_object']['material']} (R={res['R_object']['value']})")


if __name__ == "__main__":
    main()
