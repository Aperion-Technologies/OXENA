#!/usr/bin/env python3
import argparse
import json
import os
import sys
import glob
import subprocess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _gaussian_kernel_1d(size=11, sigma=1.5):
    x = np.arange(size) - (size - 1) / 2
    k = np.exp(-x**2 / (2 * sigma**2))
    return k / k.sum()

def _filter2d_valid(img, kernel):
    n = len(kernel)
    h, w = img.shape
    if h < n or w < n:
        return np.array([[0.0]])
    out_h, out_w = h - n + 1, w - n + 1
    row_out = np.zeros((out_h, w))
    for i in range(n):
        row_out += kernel[i] * img[i:i + out_h, :]
    col_out = np.zeros((out_h, out_w))
    for i in range(n):
        col_out += kernel[i] * row_out[:, i:i + out_w]
    return col_out

def _ssim_single(img1, img2, L=1.0, K1=0.01, K2=0.03, win=11, sigma=1.5):
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2
    k = _gaussian_kernel_1d(win, sigma)
    mu1 = _filter2d_valid(img1, k)
    mu2 = _filter2d_valid(img2, k)
    s1 = _filter2d_valid(img1**2, k) - mu1**2
    s2 = _filter2d_valid(img2**2, k) - mu2**2
    s12 = _filter2d_valid(img1 * img2, k) - mu1 * mu2
    num = (2*mu1*mu2 + C1) * (2*s12 + C2)
    den = (mu1**2 + mu2**2 + C1) * (s1 + s2 + C2)
    m = num / np.maximum(den, 1e-30)
    return float(m.mean())

def ms_ssim(img1, img2, n_scales=5, L=None):
    if L is None:
        L = max(np.nanmax(img1), np.nanmax(img2), 1e-10)
    a = np.clip(np.nan_to_num(img1, 0.0), 0, L) / L
    b = np.clip(np.nan_to_num(img2, 0.0), 0, L)
    weights = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
    weights = weights[:n_scales]
    weights = weights / weights.sum()
    total = 0.0
    for s in range(n_scales):
        if s > 0:
            h, w = a.shape
            if h < 2 or w < 2:
                break
            a = 0.25*(a[:h:2, :w:2] + a[:h:2, 1::2] + a[1::2, :w:2] + a[1::2, 1::2])
            b = 0.25*(b[:h:2, :w:2] + b[:h:2, 1::2] + b[1::2, :w:2] + b[1::2, 1::2])
        if a.shape[0] < 11 or a.shape[1] < 11:
            break
        total += weights[s] * _ssim_single(a, b, L=1.0)
    return total


def rasterize_gt(phantom_parts, materials, N, voxel_mm, slice_z_mm, Eref_kev=662.0):
    half = 0.5 * (N - 1)
    axes = (np.arange(N) - half) * voxel_mm
    X, Y = np.meshgrid(axes, axes, indexing="ij")
    Z = np.full_like(X, slice_z_mm)

    mat_names = sorted(materials.keys())
    mat_idx = {n: i+1 for i, n in enumerate(mat_names)}

    MU_RHO_AT_EREF = {
        "Fe": 0.0599, "Cu": 0.0600, "C": 0.0637, "O": 0.0639, "Al": 0.0614,
    }
    formula_mu = {}
    for name, info in materials.items():
        f = info.get("formula", name)
        formula_mu[name] = MU_RHO_AT_EREF.get(f, 0.05)

    mu_gt = np.zeros((N, N))
    mat_gt = np.zeros((N, N), dtype=np.uint8)
    rho_gt = np.zeros((N, N))

    for p in phantom_parts:
        mname = p["material"]
        mi = mat_idx.get(mname, 0)
        rho = materials[mname]["density_g_cm3"]
        x, y, z = p["pos_mm"]
        dx = axes - x
        dy = axes - y
        dz = abs(Z[0, 0] - z) if Z.ndim == 2 else abs(Z - z)

        if p["type"] == "box":
            hx, hy, hz = p["half_mm"]
            inside = ((np.abs(dx) <= hx)[:, None] & (np.abs(dy) <= hy)[None, :]
                      & (dz <= hz))
        elif p["type"] == "sphere":
            r = p["radius_mm"]
            r2 = (dx**2)[:, None] + (dy**2)[None, :] + dz**2
            inside = r2 <= r * r
        elif p["type"] in ("cyl", "tube"):
            r = p["radius_mm"]
            hz = p["halfz_mm"]
            d2 = (dx**2)[:, None] + (dy**2)[None, :]
            if p["type"] == "cyl":
                inside = (d2 <= r*r) & (dz <= hz)
            else:
                ri = p.get("rmin_mm", 0)
                inside = (d2 >= ri*ri) & (d2 <= r*r) & (dz <= hz)
        else:
            continue

        mu_gt[inside] = rho * formula_mu[mname]
        mat_gt[inside] = mi
        rho_gt[inside] = rho

    return mu_gt, mat_gt, rho_gt, mat_names


def rmse(pred, ref, mask=None):
    if mask is not None:
        p, r = pred[mask], ref[mask]
    else:
        p, r = pred.ravel(), ref.ravel()
    d = p[np.isfinite(p)] - r[np.isfinite(p)]
    return float(np.sqrt(np.mean(d**2))) if len(d) > 0 else np.nan

def iou(seg1, seg2):
    inter = np.sum(seg1 & seg2)
    union = np.sum(seg1 | seg2)
    return float(inter / union) if union > 0 else 0.0

def confusion_matrix(pred_labels, true_labels, K):
    cm = np.zeros((K, K), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        if 0 <= t < K and 0 <= p < K:
            cm[t, p] += 1
    return cm

def density_bias(rho_pred, rho_gt, mask=None):
    if mask is not None:
        p, g = rho_pred[mask], rho_gt[mask]
    else:
        p, g = rho_pred.ravel(), rho_gt.ravel()
    fin = np.isfinite(p) & np.isfinite(g) & (g > 0)
    if not fin.any():
        return {"mae": np.nan, "bias": np.nan, "rel_bias": np.nan}
    d = p[fin] - g[fin]
    return {"mae": float(np.mean(np.abs(d))),
            "bias": float(np.mean(d)),
            "rel_bias": float(np.mean(d / g[fin]))}

def detection_metrics(mu, region_mask, bg_mask):
    a = mu[region_mask]
    b = mu[bg_mask]
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return {"dprime": np.nan, "auc": np.nan, "p": np.nan,
                "n_signal": len(a), "n_bg": len(b)}
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    dp = (ma - mb) / np.sqrt(va + vb + 1e-30)
    from scipy import stats as _st
    try:
        u, p = _st.mannwhitneyu(a, b, alternative="greater")
        auc = u / (len(a) * len(b))
    except ImportError:
        allv = np.concatenate([a, b])
        ranks = np.argsort(np.argsort(allv)) + 1
        ra = ranks[:len(a)]
        auc = (ra.sum() - len(a)*(len(a)+1)/2) / (len(a) * len(b))
        p = 1 - 0.5 * (1 + np.math.erf(dp / np.sqrt(2)))
    return {"dprime": float(dp), "auc": float(auc), "p": float(p),
            "n_signal": len(a), "n_bg": len(b)}


def validate(dat_dir, config_path=None, out_dir=None):
    analyzed = os.path.join(dat_dir, "analyzed")
    recon_dir = os.path.join(analyzed, "recon")
    nonimg_dir = os.path.join(analyzed, "nonimaging")

    if config_path is None:
        for c in glob.glob(os.path.join(os.path.dirname(dat_dir), "configs", "*.json")):
            config_path = c
            break
    cfg = json.load(open(config_path))
    phantom = cfg["phantom"]
    materials = cfg["materials"]

    from xenaio import read_view
    flat = read_view(os.path.join(dat_dir, "flat.dat"))
    nu, nv = flat["nu"], flat["nv"]
    mag = flat["sdd_mm"] / flat["sod_mm"]
    Eref = flat["res_eref_keV"]

    mu_path = os.path.join(recon_dir, "mu_p_eff.npy")
    if not os.path.exists(mu_path):
        return {"error": f"no {mu_path} — run stage 3 first"}
    mu_rec = np.load(mu_path)
    N, _, S = mu_rec.shape
    _rho = None
    _rho_path = os.path.join(nonimg_dir, "rho_eff.npy")
    if os.path.exists(_rho_path):
        try:
            _rho = np.load(_rho_path)
        except Exception:
            _rho = None
    _S2 = _rho.shape[2] if _rho is not None else 0
    S = min(S, _S2) if _S2 > 0 else S
    voxel = 2 * 3300.0 / N

    slice_z_path = os.path.join(recon_dir, "slice_z_mm.npy")
    slice_z = np.load(slice_z_path) if os.path.exists(slice_z_path) else np.zeros(S)

    results = {"n_slices": S, "grid_N": N, "voxel_mm": round(voxel, 2)}
    all_rmse = []
    all_ssim = []
    all_rho_bias = []
    cm_total = None
    mat_names = None

    for si in range(S):
        z = slice_z[si] if si < len(slice_z) else 0
        mu_gt, mat_gt, rho_gt, mn = rasterize_gt(phantom, materials, N, voxel, z, Eref)
        mat_names = mn
        mu_r = mu_rec[:, :, si]

        valid = np.isfinite(mu_r)

        r = rmse(mu_r, mu_gt, valid)
        all_rmse.append(r)

        L = max(mu_gt.max(), mu_r[np.isfinite(mu_r)].max() if np.any(np.isfinite(mu_r)) else 1, 1e-10)
        s = ms_ssim(mu_r, mu_gt, n_scales=4, L=L)
        all_ssim.append(s)

        w_files = glob.glob(os.path.join(nonimg_dir, "w_*.npy"))
        if w_files and si == S // 2:
            K = len(mat_names)
            pred_labels = np.zeros(N * N, dtype=int)
            w_stack = np.zeros((N, N, K))
            for ki, mname in enumerate(mat_names):
                wp = os.path.join(nonimg_dir, f"w_{mname}.npy")
                if os.path.exists(wp):
                    w = np.load(wp)[:, :, min(si, np.load(wp).shape[2]-1)]
                    w_stack[:, :, ki] = w
            pred_labels = np.argmax(w_stack, axis=2)
            true_labels = (mat_gt - 1).clip(0, K-1)
            cm = confusion_matrix(pred_labels.ravel(), true_labels.ravel(), K)
            cm_total = cm

            rho_path = os.path.join(nonimg_dir, "rho_eff.npy")
            if os.path.exists(rho_path):
                rho_rec = np.load(rho_path)[:, :, min(si, np.load(rho_path).shape[2]-1)]
                db = density_bias(rho_rec, rho_gt, (mat_gt > 0) & np.isfinite(rho_rec))
                all_rho_bias.append(db)

    results["rmse_mu"] = float(np.nanmean(all_rmse))
    results["ms_ssim"] = float(np.nanmean(all_ssim))

    seg_path = os.path.join(nonimg_dir, "segmentation.npy")
    try:
        seg_rec = np.load(seg_path)
    except Exception:
        seg_rec = None
    if seg_rec is not None:
        si = S // 2
        z = slice_z[si] if si < len(slice_z) else 0
        mu_gt, mat_gt, rho_gt, _ = rasterize_gt(phantom, materials, N, voxel, z, Eref)
        seg_gt = mat_gt > 0
        results["iou_segmentation"] = iou(seg_rec, seg_gt)
    else:
        results["iou_segmentation"] = np.nan

    if cm_total is not None:
        results["confusion_matrix"] = cm_total.tolist()
        results["material_names"] = mat_names
        diag = np.diag(cm_total)
        row_sums = cm_total.sum(axis=1)
        results["material_accuracy"] = {
            n: float(diag[i] / row_sums[i]) if row_sums[i] > 0 else np.nan
            for i, n in enumerate(mat_names)}

    if all_rho_bias:
        results["density_bias_mae"] = float(np.mean([d["mae"] for d in all_rho_bias]))
        results["density_bias_rel"] = float(np.mean([d["rel_bias"] for d in all_rho_bias]))
    else:
        results["density_bias_mae"] = np.nan
        results["density_bias_rel"] = np.nan

    si = S // 2
    z = slice_z[si] if si < len(slice_z) else 0
    mu_gt_c, mat_gt_c, rho_gt_c, mn = rasterize_gt(phantom, materials, N, voxel, z, Eref)
    mu_rec_c = mu_rec[:, :, si]
    dense_mat = mn[np.argmax([materials[n]["density_g_cm3"] for n in mn])]
    dense_mask = mat_gt_c == (mn.index(dense_mat) + 1)
    bg_mask = mat_gt_c == 0
    det = detection_metrics(mu_rec_c, dense_mask, bg_mask)
    results["detection_dprime"] = det["dprime"]
    results["detection_auc"] = det["auc"]
    results["detection_p"] = det["p"]

    print("=" * 60)
    print("STAGE 5: VALIDATION vs CAD GROUND TRUTH")
    print("=" * 60)
    print(f"  RMSE (mu):        {results['rmse_mu']:.6f}  1/mm")
    print(f"  MS-SSIM:          {results['ms_ssim']:.4f}")
    print(f"  IoU (segment):    {results['iou_segmentation']:.4f}")
    if "material_accuracy" in results:
        print(f"  Material accuracy:")
        for n, acc in results["material_accuracy"].items():
            print(f"    {n:8s} {acc:.3f}")
    print(f"  Density bias:     mae={results['density_bias_mae']:.4f}  "
          f"rel={results['density_bias_rel']:.4f}")
    print(f"  Detection (d'):   {results['detection_dprime']:.2f}  "
          f"AUC={results['detection_auc']:.4f}  p={results['detection_p']:.2e}")

    if out_dir is None:
        out_dir = os.path.join(analyzed, "validation")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  -> {out_dir}/metrics.json")

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dat_dir")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    validate(args.dat_dir, args.config, args.out)

if __name__ == "__main__":
    main()
