#!/usr/bin/env python3
import argparse
import json
import os
import sys
import glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xenaio import read_view, load_config, view_angles, spectrum_grid



def compute_expected_counts(cfg, phantom_parts, materials, angles, det_params, flat):
    from xcom import mu_over_rho

    nu, nv = det_params["nu"], det_params["nv"]
    pitch, thick = det_params["pitch_mm"], det_params["thickness_mm"]
    sod, sdd = cfg["sod_mm"], cfg["sod_mm"] and cfg["sdd_mm"] or cfg["sdd_mm"]
    V = len(angles)
    nb = len(cfg["bins_keV"]) - 1
    bin_edges = cfg["bins_keV"]

    spec_E, spec_W = spectrum_grid(cfg)
    spec_W = spec_W / spec_W.sum()

    mat_names = sorted(materials.keys())
    mat_mu = {}
    for mn in mat_names:
        formula = materials[mn].get("formula", mn)
        rho = materials[mn]["density_g_cm3"]
        mu_over_rho_vals = mu_over_rho(formula, spec_E)
        mat_mu[mn] = rho * np.array(mu_over_rho_vals)

    C = np.zeros((nb, len(spec_E)))
    for k in range(nb):
        mask = (spec_E >= bin_edges[k]) & (spec_E < bin_edges[k + 1])
        if k == nb - 1:
            mask |= (spec_E == bin_edges[k + 1])
        C[k, mask] = spec_W[mask]
        s = C[k].sum()
        if s > 0:
            C[k] /= s

    eff = 0.22

    N_per_view = cfg["n_primaries_per_view"]
    hit_frac = 0.58

    gt_cfg = cfg.get("ground_truth", {})
    vox = gt_cfg.get("voxel_mm", 20.0)
    grid = gt_cfg.get("grid_mm", 7000.0)
    nx = ny = nz = int(grid / vox)
    if nx % 2:
        nx += 1
    axes = (np.arange(nx) - nx / 2 + 0.5) * vox

    mu_grid = np.zeros((nx, ny, nz), dtype=np.float64)
    mat_grid = np.zeros((nx, ny, nz), dtype=np.uint8)
    rho_grid = np.zeros((nx, ny, nz), dtype=np.float32)
    for p in phantom_parts:
        mn = p["material"]
        mi = mat_names.index(mn) + 1
        rho = materials[mn]["density_g_cm3"]
        x, y, z = p["pos_mm"]
        dx = axes - x
        dy = axes - y
        for k2 in range(0, nz, 64):
            z1 = min(k2 + 64, nz)
            dz = np.abs(axes[z0:z1] - z) if z0 is not None else np.abs(axes[k2:z1] - z)
        X, Y, Z = np.meshgrid(axes, axes, axes, indexing="ij")
        if p["type"] == "box":
            hx, hy, hz = p["half_mm"]
            inside = (np.abs(X - x) <= hx) & (np.abs(Y - y) <= hy) & (np.abs(Z - z) <= hz)
        elif p["type"] == "sphere":
            r = p["radius_mm"]
            inside = (X - x)**2 + (Y - y)**2 + (Z - z)**2 <= r * r
        elif p["type"] in ("cyl", "tube"):
            r = p["radius_mm"]
            hz = p["halfz_mm"]
            d2 = (X - x)**2 + (Y - y)**2
            inside = (d2 <= r * r) & (np.abs(Z - z) <= hz)
            if p["type"] == "tube":
                ri = p.get("rmin_mm", 0)
                inside &= (d2 >= ri * ri)
        else:
            continue
        mat_grid[inside] = mi
        rho_grid[inside] = rho

    return None, mat_grid, rho_grid, mat_names


def compute_expected_from_gt(cfg, angles, det_params):
    pass



def neyman_pearson_lr(y, y0, eps=0.5):
    y = np.asarray(y, dtype=np.float64).ravel()
    y0 = np.maximum(np.asarray(y0, dtype=np.float64).ravel(), eps)

    valid = (y0 > eps) & (y > 0)

    if not np.any(valid):
        return 0.0, 0

    y_v = y[valid]
    y0_v = y0[valid]


    llr = np.sum(y_v * np.log(np.maximum(y_v, 1e-10) / y0_v) - (y_v - y0_v))

    var_h0 = np.sum(y0_v)
    sigma = np.sqrt(max(var_h0, 1.0))

    return float(llr / sigma), int(np.sum(valid))


def neyman_pearson_per_cell(y, y0, cell_mask, eps=0.5):
    y_sub = y[cell_mask]
    y0_sub = y0[cell_mask]
    return neyman_pearson_lr(y_sub, y0_sub)



def r_value(y, y_bin_low, y_bin_high, flat_low=None, flat_high=None):
    y_low = np.sum(y[..., y_bin_low]).astype(np.float64)
    y_high = np.sum(y[..., y_bin_high]).astype(np.float64)

    if y_low < 1 or y_high < 1:
        return np.nan, 0.0

    R_raw = np.log(y_low / y_high)
    if flat_low is not None and flat_high is not None and flat_low > 0 and flat_high > 0:
        R = R_raw - np.log(flat_low / flat_high)
    else:
        R = R_raw

    snr = abs(R) / np.sqrt(1.0 / y_low + 1.0 / y_high)

    return float(R), float(snr)


def classify_from_r(R, thresholds=None, mev=True):
    if np.isnan(R):
        return "unknown"
    if thresholds is not None:
        if R < thresholds[0]:
            return "organic"
        elif R < thresholds[1]:
            return "light_metal"
        else:
            return "dense_metal"
    if mev:
        if R < -0.45:
            return "organic"
        elif R < -0.15:
            return "light_metal"
        else:
            return "dense_metal"
    else:
        if R < 0.02:
            return "organic"
        elif R < 0.15:
            return "light_metal"
        else:
            return "dense_metal"



def estimate_mass(delta_lambda, y0_total, mu_anomaly, rho_anomaly):
    return np.nan



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dat_dir")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--scan-grid", type=int, default=8,
                    help="localization grid resolution (NxNxN cells)")
    ap.add_argument("--bin-low", type=int, default=1, help="low energy bin index")
    ap.add_argument("--bin-high", type=int, default=3, help="high energy bin index")
    args = ap.parse_args()

    dat_dir = args.dat_dir
    analyzed = os.path.join(dat_dir, "analyzed")
    out_dir = args.out or os.path.join(analyzed, "detection")
    os.makedirs(out_dir, exist_ok=True)

    if args.config is None:
        for c in sorted(glob.glob(os.path.join(os.path.dirname(dat_dir),
                                                "configs", "*.json"))):
            args.config = c
            break
    cfg = json.load(open(args.config))

    print("=" * 60)
    print("DETECTION + CLASSIFICATION (projection domain, no recon)")
    print("=" * 60)

    files = sorted(glob.glob(os.path.join(dat_dir, "view_*.dat")))
    V = len(files)
    views = [read_view(f) for f in files]
    flat = read_view(os.path.join(dat_dir, "flat.dat"))
    nu, nv, nb, ncat = views[0]["nu"], views[0]["nv"], views[0]["nb"], views[0]["ncat"]

    y = np.stack([v["counts_total"].transpose(1, 2, 0) for v in views],
                 axis=-1)
    y = y.transpose(3, 0, 1, 2)

    y0_flat = flat["counts_total"]
    y0_flat = y0_flat.transpose(1, 2, 0)

    N_flat = flat["n_events"]
    N_view = views[0]["n_events"]

    y0_flat_normalized = y0_flat * (N_view / N_flat)

    print(f"loaded {V} views, {nu}x{nv} px, {nb} bins")
    print(f"counts: total={int(y.sum())}, per view ~{int(y[0].sum())}")

    gt_path = os.path.join(dat_dir, "gt.npz")
    if not os.path.exists(gt_path):
        print("ERROR: no gt.npz — run tools/ground_truth.py first")
        return

    gt = np.load(gt_path)
    T_bin = gt["T_bin"]

    det_eff = 0.22

    y0 = np.zeros_like(y, dtype=np.float64)
    y0_flat_T = y0_flat_normalized
    for v in range(V):
        Tb = T_bin[v]
        y0[v] = y0_flat_T * Tb

    print(f"H0 expected counts: total={y0.sum():.0f}")
    print(f"measured counts:    total={y.sum():.0f}")

    Lambda, n_eff = neyman_pearson_lr(y, y0)
    print(f"\nGlobal Neyman-Pearson LR: Lambda = {Lambda:.2f}  "
          f"(n_effective = {n_eff})")
    print(f"  (Under H0: Lambda ~ N(0,1); |Lambda| > 3 -> significant)")
    if abs(Lambda) > 3:
        print(f"  -> SIGNIFICANT DEVIATION from empty-container H0 (|Lambda|={abs(Lambda):.1f})")
    else:
        print(f"  -> consistent with H0 (no significant anomaly)")

    print(f"\nLocalization (per-pixel Lambda map):")

    Lambda_map = np.zeros((nu, nv))
    for u in range(nu):
        for v in range(nv):
            y_px = y[:, u, v, :].ravel()
            y0_px = y0[:, u, v, :].ravel()
            lam, _ = neyman_pearson_lr(y_px, y0_px)
            Lambda_map[u, v] = lam

    flat_lam = Lambda_map.ravel()
    top_idx = np.argsort(flat_lam)[::-1][:10]
    print(f"  top-10 anomalous pixels (Lambda, u, v):")
    for i, idx in enumerate(top_idx):
        u, v = np.unravel_index(idx, Lambda_map.shape)
        print(f"    {i+1:2d}: Lambda={flat_lam[idx]:+6.1f}  u={u:3d}  v={v:3d}")

    np.save(os.path.join(out_dir, "lambda_map.npy"), Lambda_map)

    print(f"\nDual-energy R-value classification:")
    print(f"  bins: low=bin{args.bin_low} (Compton), high=bin{args.bin_high} (Compton+pair)")

    flat_lo = float(y0_flat_normalized[..., args.bin_low].sum())
    flat_hi = float(y0_flat_normalized[..., args.bin_high].sum())
    R_global, snr_R = r_value(y, args.bin_low, args.bin_high, flat_lo, flat_hi)
    print(f"  global: R = {R_global:.4f}  (SNR = {snr_R:.1f})")
    print(f"  classification: {classify_from_r(R_global)}")

    if top_idx.size > 0:
        u_top, v_top = np.unravel_index(top_idx[0], Lambda_map.shape)
        roi_size = 10
        u0 = max(0, u_top - roi_size // 2)
        u1 = min(nu, u0 + roi_size)
        v0 = max(0, v_top - roi_size // 2)
        v1 = min(nv, v0 + roi_size)
        y_roi = y[:, u0:u1, v0:v1, :]
        R_roi, snr_roi = r_value(y_roi, args.bin_low, args.bin_high, flat_lo, flat_hi)
        print(f"  ROI (10x10 px around top anomaly): R = {R_roi:.4f}  (SNR = {snr_roi:.1f})")
        print(f"  ROI classification: {classify_from_r(R_roi)}")

    print(f"\nPer-bin statistics:")
    for b in range(nb):
        y_b = y[..., b]
        y0_b = y0[..., b]
        ratio = y_b.sum() / max(y0_b.sum(), 1)
        print(f"  bin {b}: measured={y_b.sum():8.0f}  expected={y0_b.sum():8.0f}  "
              f"ratio={ratio:.3f}")

    results = {
        "lambda_global": Lambda,
        "n_effective": n_eff,
        "significant": abs(Lambda) > 3,
        "r_value_global": R_global,
        "r_value_snr": snr_R,
        "classification_global": classify_from_r(R_global),
        "counts_total": int(y.sum()),
        "expected_total": float(y0.sum()),
    }
    if top_idx.size > 0:
        results["top_anomaly_lambda"] = float(flat_lam[top_idx[0]])
        results["top_anomaly_uv"] = [int(u_top), int(v_top)]
        results["r_value_roi"] = R_roi
        results["classification_roi"] = classify_from_r(R_roi)

    with open(os.path.join(out_dir, "detection_report.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n-> {out_dir}/detection_report.json")
    print(f"-> {out_dir}/lambda_map.npy")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))

        ax = axes[0, 0]
        im = ax.imshow(Lambda_map, cmap="RdBu_r", vmin=-5, vmax=5)
        ax.set_title("Lambda map (per-pixel LR)")
        plt.colorbar(im, ax=ax, label="Lambda")

        ax = axes[0, 1]
        im = ax.imshow(y[0].sum(axis=2).T, cmap="hot")
        ax.set_title("Measured counts (view 0, all bins)")
        plt.colorbar(im, ax=ax)

        ax = axes[0, 2]
        im = ax.imshow(y0[0].sum(axis=2).T, cmap="hot")
        ax.set_title("Expected counts H0 (view 0)")
        plt.colorbar(im, ax=ax)

        ax = axes[1, 0]
        resid = y[0].sum(axis=2).T - y0[0].sum(axis=2).T
        im = ax.imshow(resid, cmap="RdBu_r")
        ax.set_title("Residual y - y0 (view 0)")
        plt.colorbar(im, ax=ax)

        ax = axes[1, 1]
        y_low = y[..., args.bin_low].sum(axis=0)
        y_high = y[..., args.bin_high].sum(axis=0)
        R_map = np.log(np.maximum(y_low, 1) / np.maximum(y_high, 1))
        im = ax.imshow(R_map.T, cmap="viridis")
        ax.set_title(f"R-value map (bin{args.bin_low}/bin{args.bin_high})")
        plt.colorbar(im, ax=ax)

        ax = axes[1, 2]
        T_meas = y.sum(axis=(0, 3)) / np.maximum(y0_flat_normalized.sum(axis=2), 1)
        im = ax.imshow(T_meas.T, cmap="gray", vmin=0, vmax=1)
        ax.set_title("Transmission (measured)")
        plt.colorbar(im, ax=ax)

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "detection_maps.png"), dpi=120)
        print(f"-> {out_dir}/detection_maps.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
