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
from matplotlib.patches import Rectangle, Circle, FancyArrow
from matplotlib.collections import LineCollection
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xenaio import read_view

MAT_COLORS = {
    'vacuum': '#000000', 'Air': '#87CEEB', 'CopperMetal': '#B87333',
    'ElectronicsMix': '#FF69B4', 'Steel': '#4682B4', 'Wood': '#8B4513'
}
MAT_LABELS = {
    'vacuum': 'Vacuum', 'Air': 'Air', 'CopperMetal': 'Cu (Faraday cage)',
    'ElectronicsMix': 'Electronics (Si/Cu)', 'Steel': 'Steel (walls)',
    'Wood': 'Wood (tables)'
}


def load_data(dat_dir):
    ds = np.load(os.path.join(dat_dir, 'dataset.npz'))
    gt = np.load(os.path.join(dat_dir, 'gt.npz'))
    det = {}
    det_path = os.path.join(dat_dir, 'analyzed', 'detection')
    if os.path.exists(os.path.join(det_path, 'lambda_map.npy')):
        det['lambda'] = np.load(os.path.join(det_path, 'lambda_map.npy'))
    views = sorted(glob.glob(os.path.join(dat_dir, 'view_*.dat')))
    flat = read_view(os.path.join(dat_dir, 'flat.dat'))
    return ds, gt, det, views, flat


def fig1_detector_views(ds, flat, out_dir, bin_edges):
    y = ds['y'].astype(float)
    I0 = ds['I0'].astype(float)
    V, nu, nv, nb = y.shape
    angles = np.array([0, 45, 90, 135]) * V / 180
    
    fig = plt.figure(figsize=(20, 12))
    gs = gridspec.GridSpec(4, nb + 1, hspace=0.3, wspace=0.25)
    
    for row, vi in enumerate(angles):
        vi = int(vi)
        theta = vi * 360 / V
        ax = fig.add_subplot(gs[row, 0])
        im = ax.imshow(y[vi].sum(axis=2).T, cmap='hot', aspect='auto')
        ax.set_title(f'θ={theta:.0f}° (all bins)', fontsize=10)
        ax.set_xlabel('u (px)', fontsize=8)
        ax.set_ylabel('v (px)', fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.02)
        
        for b in range(nb):
            ax = fig.add_subplot(gs[row, b + 1])
            im = ax.imshow(y[vi, :, :, b].T, cmap='hot', aspect='auto')
            ax.set_title(f'bin{b} [{bin_edges[b]:.0f}-{bin_edges[b+1]:.0f} keV]',
                        fontsize=8)
            ax.set_xlabel('u', fontsize=6)
            plt.colorbar(im, ax=ax, fraction=0.02)
    
    ax = fig.add_subplot(gs[3, 0])
    im = ax.imshow(I0.sum(axis=2).T, cmap='hot', aspect='auto')
    ax.set_title('Flat field I0 (all bins)', fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.02)
    for b in range(nb):
        ax = fig.add_subplot(gs[3, b + 1])
        im = ax.imshow(I0[:, :, b].T, cmap='hot', aspect='auto')
        ax.set_title(f'Flat bin{b}', fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.02)
    
    fig.suptitle('What the detector sees: measured counts at 4 angles + flat field', 
                 fontsize=14, fontweight='bold')
    fig.savefig(os.path.join(out_dir, 'detector_views.png'), dpi=100)
    plt.close(fig)
    print('-> detector_views.png')


def fig2_ray_tracing(gt, views, out_dir, phantom_parts, materials):
    mat_grid = gt['mat_grid']
    rho_grid = gt['rho_grid']
    mat_names = [str(m) for m in gt['material_names']]
    voxel_mm = float(gt['voxel_mm'])
    grid_mm = gt['grid_mm']
    
    nz = mat_grid.shape[2]
    z_axes = (np.arange(nz) - nz / 2 + 0.5) * voxel_mm
    z_target = -800.0
    kz = np.argmin(np.abs(z_axes - z_target))
    
    cross = mat_grid[:, :, kz]
    rho_cross = rho_grid[:, :, kz]
    nx, ny = cross.shape
    x_axes = (np.arange(nx) - nx / 2 + 0.5) * voxel_mm
    y_axes = (np.arange(ny) - ny / 2 + 0.5) * voxel_mm
    
    fig, axes = plt.subplots(2, 5, figsize=(28, 12))
    
    for row in range(2):
        ax = axes[row, 0]
        rgb = np.zeros((ny, nx, 3))
        for mi in range(len(mat_names)):
            mask = cross.T == mi
            color = MAT_COLORS.get(mat_names[mi], '#808080')
            rgb[mask] = np.array([int(color[i:i+2], 16) / 255 for i in (1, 3, 5)])
        ax.imshow(rgb, extent=[x_axes[0], x_axes[-1], y_axes[0], y_axes[-1]],
                  origin='lower', aspect='equal')
        ax.set_title(f'CAD cross-section z={z_axes[kz]:.0f}mm\n(materials)', fontsize=10)
        ax.set_xlabel('x (mm)', fontsize=8)
        ax.set_ylabel('y (mm)', fontsize=8)
        for mi in range(1, len(mat_names)):
            if mi in cross:
                ax.plot([], [], 's', color=MAT_COLORS.get(mat_names[mi], '#808080'),
                        markersize=8, label=MAT_LABELS.get(mat_names[mi], mat_names[mi]))
        ax.legend(fontsize=7, loc='upper right', framealpha=0.8)
    
    SOD = 800000
    det_half = 2560
    ray_angles = [0, 30, 60, 90]
    
    for col, theta_deg in enumerate(ray_angles):
        theta = np.radians(theta_deg)
        src = (-SOD * np.cos(theta), -SOD * np.sin(theta))
        
        det_c = ((SOD - SOD + 3800) * np.cos(theta), 3800 * np.sin(theta))
        
        for row in range(2):
            ax = axes[row, col + 1]
            rgb = np.zeros((ny, nx, 3))
            for mi in range(len(mat_names)):
                mask = cross.T == mi
                color = MAT_COLORS.get(mat_names[mi], '#808080')
                rgb[mask] = np.array([int(color[i:i+2], 16) / 255 for i in (1, 3, 5)]) * 0.5
            ax.imshow(rgb, extent=[x_axes[0], x_axes[-1], y_axes[0], y_axes[-1]],
                      origin='lower', aspect='equal')
            
            n_rays = 20
            for ri in range(n_rays):
                s = np.linspace(-1500, 1500, n_rays)[ri]
                d = (np.cos(theta), np.sin(theta))
                n = (-np.sin(theta), np.cos(theta))
                t_vals = np.linspace(-3000, 3000, 50)
                px = s * n[0] + t_vals * d[0]
                py = s * n[1] + t_vals * d[1]
                
                att = 0.0
                for k in range(len(t_vals) - 1):
                    xm = (px[k] + px[k+1]) / 2
                    ym = (py[k] + py[k+1]) / 2
                    ix = np.searchsorted(x_axes, xm) - 1
                    iy = np.searchsorted(y_axes, ym) - 1
                    if 0 <= ix < nx and 0 <= iy < ny:
                        mi = cross[ix, iy]
                        if mi > 0:
                            rho = rho_cross[ix, iy]
                            mu = rho * 0.03
                            dl = np.hypot(px[k+1]-px[k], py[k+1]-py[k]) / 10
                            att += mu * dl
                
                color = plt.cm.RdYlBu_r(min(att / 10, 1.0))
                alpha = 0.7
                ax.plot(px, py, '-', color=color, alpha=alpha, linewidth=0.8)
            
            ax.plot(src[0], src[1], 'r*', markersize=15, zorder=10)
            ax.annotate('source', src, textcoords='offset points',
                       xytext=(5, 5), fontsize=8, color='red')
            
            ax.set_xlim(-3500, 4000)
            ax.set_ylim(-3500, 3500)
            ax.set_title(f'θ={theta_deg}° (rays colored by attenuation)', fontsize=9)
            ax.set_xlabel('x (mm)', fontsize=8)
            ax.set_ylabel('y (mm)', fontsize=8)
            ax.set_aspect('equal')
    
    fig.suptitle('Ray tracing through the CAD phantom\n'
                 '(top row: material map + rays, bottom row: same with attenuation coloring)',
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'ray_tracing.png'), dpi=100)
    plt.close(fig)
    print('-> ray_tracing.png')


def fig3_material_maps(ds, gt, flat, out_dir, bin_edges):
    y = ds['y'].astype(float)
    I0 = ds['I0_ideal'].astype(float)
    T_bin = gt['T_bin']
    mat_grid = gt['mat_grid']
    mat_names = [str(m) for m in gt['material_names']]
    rho_grid = gt['rho_grid']
    
    V, nu, nv, nb = y.shape
    
    T_meas = np.zeros_like(y)
    for v in range(V):
        for b in range(nb):
            T_meas[v, :, :, b] = y[v, :, :, b] / np.maximum(I0[:, :, b], 1)
    
    bin_lo, bin_hi = 1, 3
    T_lo = T_meas[:, :, :, bin_lo].mean(axis=0)
    T_hi = T_meas[:, :, :, bin_hi].mean(axis=0)
    I0_lo = I0[:, :, bin_lo]
    I0_hi = I0[:, :, bin_hi]
    
    with np.errstate(divide='ignore', invalid='ignore'):
        R_map = np.log(np.maximum(T_lo, 1e-10) / np.maximum(T_hi, 1e-10)) - \
                np.log(np.maximum(I0_lo, 1e-10) / np.maximum(I0_hi, 1e-10))
    R_map = np.nan_to_num(R_map, nan=0.0)
    
    resid = (y.mean(axis=0) - T_bin.mean(axis=0) * I0)
    resid_sum = resid.sum(axis=2)
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    ax = axes[0, 0]
    im = ax.imshow(T_lo.T, cmap='gray', vmin=0, vmax=0.1)
    ax.set_title(f'Transmission bin{bin_lo} ({bin_edges[bin_lo]:.0f}-{bin_edges[bin_lo+1]:.0f} keV)', fontsize=10)
    plt.colorbar(im, ax=ax, label='T')
    
    ax = axes[0, 1]
    im = ax.imshow(T_hi.T, cmap='gray', vmin=0, vmax=0.1)
    ax.set_title(f'Transmission bin{bin_hi} ({bin_edges[bin_hi]:.0f}-{bin_edges[bin_hi+1]:.0f} keV)', fontsize=10)
    plt.colorbar(im, ax=ax, label='T')
    
    ax = axes[0, 2]
    im = ax.imshow(R_map.T, cmap='RdYlBu', vmin=-1.0, vmax=0.5)
    ax.set_title('R-value map (dual-energy)', fontsize=10)
    plt.colorbar(im, ax=ax, label='R')
    ax.axhline(nv//2, color='cyan', linewidth=0.5, alpha=0.5)
    ax.axvline(nu//2, color='cyan', linewidth=0.5, alpha=0.5)
    
    ax = axes[0, 3]
    im = ax.imshow(resid_sum.T, cmap='RdBu_r', vmin=-50, vmax=50)
    ax.set_title('Residual (measured − expected)', fontsize=10)
    plt.colorbar(im, ax=ax, label='counts')
    
    ax = axes[1, 0]
    valid = (T_lo > 0.001) & (T_hi > 0.001)
    R_valid = R_map[valid]
    ax.hist(R_valid, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax.axvline(-0.45, color='green', linestyle='--', label='organic threshold')
    ax.axvline(-0.15, color='red', linestyle='--', label='metal threshold')
    ax.set_xlabel('R-value')
    ax.set_ylabel('pixel count')
    ax.set_title('R-value distribution (material histogram)', fontsize=10)
    ax.legend(fontsize=8)
    
    ax = axes[1, 1]
    zones = np.zeros((nu, nv), dtype=int)
    for u in range(nu):
        for v in range(nv):
            zone_u = 0 if u < nu//3 else 1 if u < 2*nu//3 else 2
            zone_v = 0 if v < nv//3 else 1 if v < 2*nv//3 else 2
            zones[u, v] = zone_v * 3 + zone_u
    ax.imshow(zones.T, cmap='tab10', interpolation='nearest')
    ax.set_title('Detector zones (3×3 grid)', fontsize=10)
    for z in range(9):
        zu, zv = z % 3, z // 3
        R_z = np.nanmean(R_map[zones == z])
        ax.text(zu * nu/3 + nu/6, zv * nv/3 + nv/6,
                f'z{z}\nR={R_z:.3f}', ha='center', fontsize=8, fontweight='bold')
    
    ax = axes[1, 2]
    zone_names = ['top-L', 'top-C', 'top-R', 'mid-L', 'mid-C', 'mid-R', 'bot-L', 'bot-C', 'bot-R']
    zone_R = [np.nanmean(R_map[zones == z]) for z in range(9)]
    zone_err = [np.nanstd(R_map[zones == z]) / np.sqrt(np.sum(zones == z)) for z in range(9)]
    ax.barh(range(9), zone_R, xerr=zone_err, color='steelblue', alpha=0.7, capsize=3)
    ax.set_yticks(range(9))
    ax.set_yticklabels(zone_names, fontsize=8)
    ax.axvline(-0.45, color='green', linestyle='--', linewidth=0.8)
    ax.axvline(-0.15, color='red', linestyle='--', linewidth=0.8)
    ax.set_xlabel('R-value')
    ax.set_title('R-value per detector zone (±SE)', fontsize=10)
    ax.invert_yaxis()
    
    ax = axes[1, 3]
    lam_path = os.path.join(out_dir, 'lambda_map.npy')
    if os.path.exists(lam_path):
        lam = np.load(lam_path)
        im = ax.imshow(lam.T, cmap='RdBu_r', vmin=-10, vmax=10)
        ax.set_title('Λ map (per-pixel detection)', fontsize=10)
        plt.colorbar(im, ax=ax, label='Λ')
    else:
        ax.text(0.5, 0.5, 'no lambda_map.npy\n(run detection.jl)', ha='center', transform=ax.transAxes)
        ax.set_title('Λ map', fontsize=10)
    
    fig.suptitle('Material analysis: transmission, R-value, residual, detection', 
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'material_decomp.png'), dpi=100)
    plt.close(fig)
    print('-> material_decomp.png')


def fig4_spectral(ds, gt, out_dir, bin_edges):
    y = ds['y'].astype(float)
    T_bin = gt['T_bin']
    V, nu, nv, nb = y.shape
    
    fig, axes = plt.subplots(3, nb, figsize=(5 * nb, 14))
    
    v_center = nv // 2
    for b in range(nb):
        ax = axes[0, b]
        sino = y[:, :, v_center, b].T
        im = ax.imshow(y[:, :, v_center, b], aspect='auto', cmap='hot')
        ax.set_title(f'Sinogram bin{b} [{bin_edges[b]:.0f}-{bin_edges[b+1]:.0f} keV]', fontsize=10)
        ax.set_xlabel('view', fontsize=8)
        ax.set_ylabel('u (px)', fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.02)
    
    for b in range(nb):
        ax = axes[1, b]
        I0_b = ds['I0'][:, :, b] if 'I0' in ds else np.ones((nu, nv))
        T_sino = y[:, :, v_center, b] / np.maximum(I0_b[:, v_center], 1)
        im = ax.imshow(T_sino, aspect='auto', cmap='gray', vmin=0, vmax=0.2)
        ax.set_title(f'Transmission bin{b}', fontsize=10)
        plt.colorbar(im, ax=ax, fraction=0.02, label='T')
    
    ax = axes[2, 0]
    T_lo = y[:, :, v_center, 1]
    T_hi = y[:, :, v_center, 3]
    I0_lo = ds['I0_ideal'][:, v_center, 1] if 'I0_ideal' in ds else 1
    I0_hi = ds['I0_ideal'][:, v_center, 3] if 'I0_ideal' in ds else 1
    R_sino = np.log(np.maximum(T_lo, 1e-10) / np.maximum(T_hi, 1e-10)) - \
              np.log(np.maximum(I0_lo, 1e-10) / np.maximum(I0_hi, 1e-10))
    im = ax.imshow(R_sino, aspect='auto', cmap='RdYlBu', vmin=-1.5, vmax=0.5)
    ax.set_title('R-value sinogram (bin1/bin3)', fontsize=10)
    plt.colorbar(im, ax=ax, label='R')
    
    ax = axes[2, 1]
    for b in range(nb):
        profile = y[0, :, v_center, b]
        ax.plot(profile, label=f'bin{b}', linewidth=1.5)
    ax.set_xlabel('u (px)')
    ax.set_ylabel('counts')
    ax.set_title('Attenuation profile θ=0° (central row)', fontsize=10)
    ax.legend(fontsize=8)
    
    ax = axes[2, 2]
    I0_bin = ds['I0_bin'] if 'I0_bin' in ds else np.zeros(nb)
    centers = [(bin_edges[b] + bin_edges[b+1]) / 2 for b in range(nb)]
    ax.bar(centers, I0_bin, width=[bin_edges[b+1]-bin_edges[b] for b in range(nb)],
           color='steelblue', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Energy (keV)')
    ax.set_ylabel('flat counts')
    ax.set_title('Incident spectrum (flat field)', fontsize=10)
    
    ax = axes[2, 3]
    for b in range(nb):
        y_b = y[:, :, :, b].sum()
        T_b = T_bin[:, :, :, b].mean()
        y0_b = T_b * (ds['I0_ideal'][:, :, b].sum() * V / 24000000)
        ax.bar(b - 0.15, y_b, width=0.3, color='steelblue', label='measured' if b == 0 else '')
        ax.bar(b + 0.15, y0_b, width=0.3, color='orange', label='expected' if b == 0 else '')
    ax.set_xlabel('bin')
    ax.set_ylabel('total counts')
    ax.set_title('Measured vs expected (all views)', fontsize=10)
    ax.legend(fontsize=8)
    
    fig.suptitle('Spectral analysis: sinograms, transmission, R-value', 
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'spectral_analysis.png'), dpi=100)
    plt.close(fig)
    print('-> spectral_analysis.png')


def fig5_3d_scatter(gt, out_dir):
    from mpl_toolkits.mplot3d import Axes3D
    
    mat_grid = gt['mat_grid']
    rho_grid = gt['rho_grid']
    mat_names = [str(m) for m in gt['material_names']]
    voxel_mm = float(gt['voxel_mm'])
    
    step = 4
    nx, ny, nz = mat_grid.shape
    xs, ys, zs, cs, ss = [], [], [], [], []
    
    for i in range(0, nx, step):
        for j in range(0, ny, step):
            for k in range(0, nz, step):
                mi = mat_grid[i, j, k]
                if mi > 0:
                    xs.append((i - nx/2) * voxel_mm / 1000)
                    ys.append((j - ny/2) * voxel_mm / 1000)
                    zs.append((k - nz/2) * voxel_mm / 1000)
                    rho = rho_grid[i, j, k]
                    cs.append(mi)
                    ss.append(max(rho * 2, 1))
    
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    unique_mats = sorted(set(cs))
    colors = [MAT_COLORS.get(mat_names[int(m)], '#808080') for m in unique_mats]
    labels = [MAT_LABELS.get(mat_names[int(m)], mat_names[int(m)]) for m in unique_mats]
    
    for mi, color, label in zip(unique_mats, colors, labels):
        mask = [c == mi for c in cs]
        ax.scatter([x for x, m in zip(xs, mask) if m],
                   [y for y, m in zip(ys, mask) if m],
                   [z for z, m in zip(zs, mask) if m],
                   c=color, s=20, label=label, alpha=0.6)
    
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_zlabel('z (m)')
    ax.set_title('CAD phantom 3D (materials, voxel size = density)')
    ax.legend(fontsize=9)
    
    fig.savefig(os.path.join(out_dir, 'phantom_3d.png'), dpi=100)
    plt.close(fig)
    print('-> phantom_3d.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dat_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    
    out_dir = args.out or os.path.join(args.dat_dir, 'visualizations')
    os.makedirs(out_dir, exist_ok=True)
    
    print("Loading data...")
    ds, gt, det, views, flat = load_data(args.dat_dir)
    bin_edges = flat['bin_edges_keV']
    
    print("Generating visualizations...")
    fig1_detector_views(ds, flat, out_dir, bin_edges)
    fig2_ray_tracing(gt, views, out_dir, None, None)
    fig3_material_maps(ds, gt, flat, out_dir, bin_edges)
    fig4_spectral(ds, gt, out_dir, bin_edges)
    fig5_3d_scatter(gt, out_dir)
    
    print(f"\nAll visualizations -> {out_dir}/")
    print("  detector_views.png    (4 angles, all bins + flat)")
    print("  ray_tracing.png       (rays through CAD, attenuation colored)")
    print("  material_decomp.png   (R-value map, zones, residual, Λ)")
    print("  spectral_analysis.png (sinograms, profiles, spectrum)")
    print("  phantom_3d.png        (3D material scatter)")


if __name__ == "__main__":
    main()
