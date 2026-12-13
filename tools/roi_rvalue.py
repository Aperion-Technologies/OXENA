#!/usr/bin/env python3
import argparse
import json
import os
import sys
import glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xenaio import read_view



CALIBRATION = {
    "H":       (1,   -0.60,  "hydrogen-rich (water, plastic, explosives)"),
    "C":       (6,   -0.59,  "organic (wood, paper, drugs, plastic)"),
    "N":       (7,   -0.58,  "nitrogen compounds (explosives)"),
    "O":       (8,   -0.57,  "oxygen-rich (water, glass)"),
    "Na":      (11,  -0.48,  "sodium (salt, coolant)"),
    "SiO2":    (11,  -0.47,  "mud brick, concrete, sand, glass"),
    "Al":      (13,  -0.44,  "aluminum (cans, frames, wiring)"),
    "Si":      (14,  -0.42,  "silicon (electronics, solar cells)"),
    "Cl":      (17,  -0.40,  "chlorine (PVC, chemicals)"),
    "K":       (19,  -0.38,  "potassium (fertilizer)"),
    "Ca":      (20,  -0.35,  "calcium (bone, cement, limestone)"),
    "Ti":      (22,  -0.31,  "titanium (alloys, aerospace)"),
    "Cr":      (24,  -0.29,  "chromium (stainless steel alloy)"),
    "Fe":      (26,  -0.27,  "steel (containers, weapons, vehicles)"),
    "Ni":      (28,  -0.25,  "nickel (batteries, alloys)"),
    "Cu":      (29,  -0.24,  "copper (wiring, motors, cages)"),
    "Zn":      (30,  -0.23,  "zinc (brass, galvanized steel)"),
    "Zr":      (40,  -0.18,  "zirconium (nuclear fuel cladding)"),
    "Mo":      (42,  -0.17,  "molybdenum (steel alloy)"),
    "Sn":      (50,  -0.15,  "tin (solder, bronze)"),
    "Ba":      (56,  -0.14,  "barium (contrast agent, drilling mud)"),
    "W":       (74,  -0.13,  "tungsten (armor, radiation shielding)"),
    "Pb":      (82,  -0.12,  "lead (shielding, batteries)"),
    "Bi":      (83,  -0.11,  "bismuth (pharmaceutical, alloys)"),
    "Th":      (90,  -0.09,  "thorium (nuclear material)"),
    "U":       (92,  -0.08,  "uranium (nuclear material)"),
    "Pu":      (94,  -0.07,  "plutonium (nuclear material)"),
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

    best_name = "unknown"
    best_diff = 999
    for name, (Z, R_ref, desc) in CALIBRATION.items():
        diff = abs(R - R_ref)
        if diff < best_diff:
            best_diff = diff
            best_name = name

    if best_diff > tolerance:
        return f"mixture/unknown", best_diff
    return best_name, best_diff



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dat_dir")
    ap.add_argument("--config", default=None)
    ap.add_argument("--bin-low", type=int, default=1)
    ap.add_argument("--bin-high", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dat_dir = args.dat_dir
    bin_lo = args.bin_low
    bin_hi = args.bin_high

    files = sorted(glob.glob(os.path.join(dat_dir, "view_*.dat")))
    if not files:
        print("ERROR: no view files")
        return
    views = [read_view(f) for f in files]
    flat = read_view(os.path.join(dat_dir, "flat.dat"))
    V = len(views)
    nu, nv, nb = views[0]["nu"], views[0]["nv"], views[0]["nb"]

    y = np.stack([v["counts_total"] for v in views], axis=0)
    y = y.transpose(0, 2, 3, 1)

    y0 = flat["counts_total"].transpose(1, 2, 0)
    scale = views[0]["n_events"] / flat["n_events"]
    y0 = y0 * scale

    N_view = views[0]["n_events"]
    print(f"loaded {V} views, {nu}x{nv} px, {nb} bins")
    print(f"counts: total={int(y.sum())}, flat_total={y0.sum():.0f}")

    y_total = y.sum(axis=3)
    y0_total = y0.sum(axis=2)

    T_avg = np.zeros((nu, nv))
    for v in range(V):
        T_avg += y_total[v] / np.maximum(y0_total, 1)
    T_avg /= V

    T_threshold = 0.95
    object_mask = T_avg < T_threshold
    
    wall_mask = T_avg < 0.7

    interior_mask = (T_avg < 0.95) & (T_avg > 0.3)

    n_obj = object_mask.sum()
    n_wall = wall_mask.sum()
    n_int = interior_mask.sum()
    print(f"\nray classification:")
    print(f"  through object (T < {T_threshold}): {n_obj}/{nu*nv} = {100*n_obj/(nu*nv):.1f}%")
    print(f"  through walls   (T < 0.7):          {n_wall}/{nu*nv} = {100*n_wall/(nu*nv):.1f}%")
    print(f"  interior region (0.3 < T < 0.95):    {n_int}/{nu*nv} = {100*n_int/(nu*nv):.1f}%")

    print(f"\n{'='*60}")
    print(f"R-VALUE ANALYSIS (bin{bin_lo} vs bin{bin_hi})")
    print(f"{'='*60}")

    flat_lo = y0[:, :, bin_lo].sum()
    flat_hi = y0[:, :, bin_hi].sum()

    def compute_R(y_subset, label, T_mean=None):
        y_lo = y_subset[..., bin_lo].sum()
        y_hi = y_subset[..., bin_hi].sum()
        if y_lo < 1 or y_hi < 1:
            return np.nan, 0, "N/A"
        R = np.log(y_lo / y_hi) - np.log(flat_lo / flat_hi)
        snr = abs(R) / np.sqrt(1.0 / max(y_lo, 1) + 1.0 / max(y_hi, 1))
        mat, err = identify_material(R, T_mean)
        return R, snr, mat

    R_all, snr_all, mat_all = compute_R(y, "ALL")
    print(f"\n  ALL rays (including empty):")
    print(f"    R = {R_all:.4f}  (SNR = {snr_all:.1f})")
    print(f"    → {mat_all}")
    print(f"    (DILUTED — many rays don't hit the object)")

    y_obj = y[:, object_mask, :].reshape(V, -1, nb) if object_mask.any() else y
    R_obj, snr_obj, mat_obj = compute_R(y_obj, "object")
    print(f"\n  OBJECT rays only (T < {T_threshold}):")
    print(f"    R = {R_obj:.4f}  (SNR = {snr_obj:.1f})")
    print(f"    → {mat_obj}")
    print(f"    (material of the dominant attenuator)")

    if wall_mask.any():
        y_wall = y[:, wall_mask, :].reshape(V, -1, nb)
        R_wall, snr_wall, mat_wall = compute_R(y_wall, "wall")
        print(f"\n  WALL rays (T < 0.7, heavy attenuation):")
        print(f"    R = {R_wall:.4f}  (SNR = {snr_wall:.1f})")
        print(f"    → {mat_wall}")
        print(f"    (material of the walls)")

    if interior_mask.any():
        y_int = y[:, interior_mask, :].reshape(V, -1, nb)
        R_int, snr_int, mat_int = compute_R(y_int, "interior")
        print(f"\n  INTERIOR rays (0.3 < T < 0.95, through rooms):")
        print(f"    R = {R_int:.4f}  (SNR = {snr_int:.1f})")
        print(f"    → {mat_int}")
        print(f"    (average material inside rooms)")

    print(f"\n{'='*60}")
    print(f"PER-ROI ANALYSIS (detector divided into 4x4 grid)")
    print(f"{'='*60}")

    grid_n = 4
    du = nu // grid_n
    dv = nv // grid_n

    results_grid = []
    for gi in range(grid_n):
        for gj in range(grid_n):
            u0, u1 = gi * du, (gi + 1) * du
            v0, v1 = gj * dv, (gj + 1) * dv
            y_roi = y[:, u0:u1, v0:v1, :]
            T_roi = T_avg[u0:u1, v0:v1].mean()

            y_lo = y_roi[:, :, :, bin_lo].sum()
            y_hi = y_roi[:, :, :, bin_hi].sum()
            flat_lo_roi = y0[u0:u1, v0:v1, bin_lo].sum()
            flat_hi_roi = y0[u0:u1, v0:v1, bin_hi].sum()

            if y_lo > 0 and y_hi > 0 and flat_lo_roi > 0 and flat_hi_roi > 0:
                R_roi = np.log(y_lo / y_hi) - np.log(flat_lo_roi / flat_hi_roi)
                snr_roi = abs(R_roi) / np.sqrt(1/max(y_lo,1) + 1/max(y_hi,1))
                mat_roi, _ = identify_material(R_roi, T_roi)
                n_counts = int(y_roi.sum())
            else:
                R_roi, snr_roi, mat_roi, n_counts = np.nan, 0, "empty", 0

            results_grid.append({
                "grid": f"({gi},{gj})", "u_range": f"{u0}-{u1}", "v_range": f"{v0}-{v1}",
                "T_mean": round(T_roi, 3), "R": round(R_roi, 4) if not np.isnan(R_roi) else None,
                "SNR": round(snr_roi, 1) if snr_roi > 0 else None,
                "material": mat_roi, "counts": n_counts
            })

    print(f"{'grid':>8s} {'u-range':>8s} {'v-range':>8s} {'T':>6s} "
          f"{'R':>8s} {'SNR':>5s} {'material':>15s} {'counts':>8s}")
    print("-" * 75)
    for r in results_grid:
        R_str = f"{r['R']:.4f}" if r['R'] is not None else "  N/A"
        snr_str = f"{r['SNR']:.1f}" if r['SNR'] is not None else " N/A"
        print(f"{r['grid']:>8s} {r['u_range']:>8s} {r['v_range']:>8s} "
              f"{r['T_mean']:>6.3f} {R_str:>8s} {snr_str:>5s} "
              f"{r['material']:>15s} {r['counts']:>8d}")

    print(f"\n{'='*60}")
    print(f"CALIBRATION TABLE (theoretical R at MeV)")
    print(f"{'='*60}")
    print(f"{'material':>10s} {'Z':>4s} {'R_thick':>8s} {'description':>40s}")
    print("-" * 70)
    for name, (Z, R, desc) in sorted(CALIBRATION.items(), key=lambda x: x[1][1]):
        print(f"{name:>10s} {Z:>4d} {R:>8.2f} {desc:>40s}")
    print(f"\n(measured R closer to 0 = beam diluted or thin object)")
    print(f"(measured R more negative = thicker/lower-Z material)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        out_dir = args.out or os.path.join(dat_dir, "analyzed", "roi_rvalue")
        os.makedirs(out_dir, exist_ok=True)

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        ax = axes[0, 0]
        im = ax.imshow(T_avg.T, cmap="gray_r", vmin=0, vmax=1)
        ax.set_title("Transmission map (avg over views)")
        plt.colorbar(im, ax=ax, label="T")
        ax.contour(object_mask.T, levels=[0.5], colors="cyan", linewidths=1)
        ax.contour(wall_mask.T, levels=[0.5], colors="red", linewidths=1)

        ax = axes[0, 1]
        R_map = np.zeros((nu, nv))
        for u in range(nu):
            for v in range(nv):
                yl = y[:, u, v, bin_lo].sum()
                yh = y[:, u, v, bin_hi].sum()
                fl = y0[u, v, bin_lo].sum()
                fh = y0[u, v, bin_hi].sum()
                if yl > 0 and yh > 0 and fl > 0 and fh > 0:
                    R_map[u, v] = np.log(yl/yh) - np.log(fl/fh)
        R_map = np.where(object_mask, R_map, np.nan)
        im = ax.imshow(R_map.T, cmap="RdYlBu", vmin=-1.0, vmax=0.5)
        ax.set_title(f"R-value map (object pixels only)")
        plt.colorbar(im, ax=ax, label="R")

        ax = axes[0, 2]
        R_valid = R_map[object_mask & np.isfinite(R_map)]
        if len(R_valid) > 0:
            ax.hist(R_valid, bins=50, color="steelblue", alpha=0.7, edgecolor="black")
        for name, (Z, R, _) in CALIBRATION.items():
            ax.axvline(R, color="red", linestyle=":", alpha=0.5)
            ax.text(R, ax.get_ylim()[1]*0.9, name, rotation=90, fontsize=7,
                    ha="right", color="red")
        ax.set_xlabel("R-value")
        ax.set_ylabel("pixel count")
        ax.set_title("R distribution (object rays)")

        ax = axes[1, 0]
        grid_R = np.array([r["R"] if r["R"] is not None else np.nan
                          for r in results_grid]).reshape(grid_n, grid_n)
        im = ax.imshow(grid_R.T, cmap="RdYlBu", vmin=-1.0, vmax=0.5)
        ax.set_title("Per-ROI R (4x4 grid)")
        plt.colorbar(im, ax=ax, label="R")
        for i in range(grid_n):
            for j in range(grid_n):
                ax.text(j, i, f"{grid_R[i,j]:.3f}" if not np.isnan(grid_R[i,j]) else "N/A",
                        ha="center", va="center", fontsize=8)

        ax = axes[1, 1]
        counts_map = y_total.mean(axis=0)
        im = ax.imshow(counts_map.T, cmap="hot")
        ax.set_title("Average counts per pixel")
        plt.colorbar(im, ax=ax)

        ax = axes[1, 2]
        ax.hist(T_avg.ravel(), bins=50, color="steelblue", alpha=0.7, edgecolor="black")
        ax.axvline(T_threshold, color="cyan", linestyle="--", label=f"object T<{T_threshold}")
        ax.axvline(0.7, color="red", linestyle="--", label="wall T<0.7")
        ax.set_xlabel("Transmission")
        ax.set_ylabel("pixel count")
        ax.set_title("Transmission distribution")
        ax.legend(fontsize=8)

        fig.suptitle("ROI-filtered R-value material identification", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "roi_rvalue.png"), dpi=120)
        print(f"\n-> {out_dir}/roi_rvalue.png")

        np.save(os.path.join(out_dir, "R_map.npy"), R_map)
        np.save(os.path.join(out_dir, "T_map.npy"), T_avg)
        np.save(os.path.join(out_dir, "object_mask.npy"), object_mask)
        with open(os.path.join(out_dir, "roi_results.json"), "w") as f:
            json.dump(results_grid, f, indent=2, default=str)
        print(f"-> {out_dir}/roi_results.json")

    except ImportError:
        pass


if __name__ == "__main__":
    main()
