#!/usr/bin/env python3
import argparse
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dat_dir")
    args = ap.parse_args()
    gt_path = os.path.join(args.dat_dir, "gt.npz")
    isfile = os.path.isfile(gt_path)
    isfile or sys.exit(f"no {gt_path}")
    gt = np.load(gt_path, allow_pickle=True)
    out = os.path.join(args.dat_dir, "analyzed")
    os.makedirs(out, exist_ok=True)

    np.save(os.path.join(out, "gt_rho.npy"), gt["rho_grid"])
    np.save(os.path.join(out, "gt_mat.npy"), gt["mat_grid"])
    np.save(os.path.join(out, "gt_mu_over_rho.npy"), np.asarray(gt["mu_over_rho"], np.float64))
    np.save(os.path.join(out, "gt_energies_keV.npy"), np.asarray(gt["energies_keV"], np.float64))
    np.save(os.path.join(out, "gt_densities.npy"), np.asarray(gt["densities"], np.float64))
    np.save(os.path.join(out, "gt_voxel_mm.npy"), np.float64(gt["voxel_mm"]))
    np.save(os.path.join(out, "gt_grid_mm.npy"), np.asarray(gt["grid_mm"], np.float64))
    with open(os.path.join(out, "gt_materials.txt"), "w") as f:
        for name in gt["material_names"]:
            f.write(str(name) + "\n")

    mats = [str(m) for m in gt["material_names"]]
    print(f"gt extracted -> {out}")
    print(f"  grid: {gt['grid_mm'].tolist()} mm @ {float(gt['voxel_mm'])} mm voxels")
    print(f"  materials: {mats}")
    print(f"  mu/rho table: {np.asarray(gt['mu_over_rho']).shape} @ "
          f"{len(gt['energies_keV'])} energies "
          f"[{gt['energies_keV'][0]:.0f}..{gt['energies_keV'][-1]:.0f}] keV")


if __name__ == "__main__":
    main()
