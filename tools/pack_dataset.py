#!/usr/bin/env python3
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xenaio import load_config, view_angles, out_dir_of, read_view, CAT_NAMES


def rot_z(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def geometry_meta(cfg, angles):
    d = cfg["detector"]
    sdd, sod = cfg["sdd_mm"], cfg["sod_mm"]
    det_c = np.array([sdd - sod, 0., 0.])
    src = np.array([-sod, 0., 0.])
    u_axis = np.array([0., 1., 0.])
    v_axis = np.array([0., 0., 1.])
    normal = np.array([1., 0., 0.])
    views = []
    for i, th in enumerate(angles):
        Rg = rot_z(-th)
        views.append({
            "view": i,
            "theta_deg": float(th),
            "n_events": None,
            "source_pos_mm": (Rg @ src).tolist(),
            "detector_center_mm": (Rg @ det_c).tolist(),
            "detector_u_axis": (Rg @ u_axis).tolist(),
            "detector_v_axis": (Rg @ v_axis).tolist(),
            "detector_normal": (Rg @ normal).tolist(),
            "object_rotation_matrix": rot_z(th).tolist(),
            "source_pos_object_frame_mm": src.tolist(),
            "detector_center_object_frame_mm": det_c.tolist(),
        })
    meta = {
        "description": "XENA Geant4 CT scan dataset",
        "conventions": {
            "simulation": "object rotated by theta about +z; source fixed at (-SOD,0,0); "
                          "detector center fixed at (SDD-SOD,0,0), front face towards source; "
                          "u axis = +y, v axis = +z",
            "gantry_equivalent": "source/detector rotated by -theta about +z, object identity "
                                 "(use for flat-panel reconstruction)",
            "rays": "pixel (u,v) center, u along detector u_axis: pos = center + "
                    "(u - (nu-1)/2)*pitch*u_axis + (v - (nv-1)/2)*pitch*v_axis",
            "counts": "y[v,u,bin] = binned detector events (NaI-like response w/ energy blur); "
                      "category arrays are ground-truth decompositions; ideal_* are incident "
                      "photon counts without detector response",
        },
        "sdd_mm": sdd, "sod_mm": sod,
        "detector": {"nu": d["nu"], "nv": d["nv"], "pitch_mm": d["pitch_mm"],
                     "thickness_mm": d["thickness_mm"], "material": d["material"],
                     "front_face_x_mm": sdd - sod - d["thickness_mm"] / 2.0},
        "bin_edges_keV": cfg["bins_keV"],
        "categories": CAT_NAMES,
        "exposure_s": cfg.get("exposure_s", 0.1),
        "source_spot_mm": cfg.get("source_spot_mm", 0.0),
        "source_emission": {"mode": cfg.get("source", {}).get("mode", "aimed"),
                            "cone_half_deg": cfg.get("source", {}).get("cone_half_deg", 0)},
        "spectrum": cfg["spectrum"],
        "views": views,
        "phantom": cfg["phantom"],
        "gdml": cfg.get("gdml", None),
        "materials": cfg["materials"],
        "detector_io": cfg.get("detector_io", {}),
        "seed": cfg.get("seed", 42),
    }
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--dark-seed", type=int, default=123)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = args.outdir or out_dir_of(cfg, args.config)
    angles = view_angles(cfg)
    prefix = cfg.get("prefix", "")

    files = sorted(glob.glob(os.path.join(out, f"{prefix}view_*.dat")))
    flat_file = os.path.join(out, f"{prefix}flat.dat")
    if not files:
        sys.exit(f"no view files found in {out} — run the Geant4 scan first")
    print(f"packing {len(files)} views from {out}")

    V, NU, NV, NB, NC = len(files), None, None, None, None
    y = None
    ycat, icat, ecat = [], [], []
    nev = []
    for i, f in enumerate(files):
        d = read_view(f)
        if i == 0:
            NU, NV, NB, NC = d["nu"], d["nv"], d["nb"], d["ncat"]
            y = np.zeros((V, NU, NV, NB), np.uint32)
            ycat = np.zeros((NC, V, NU, NV, NB), np.uint32)
            icat = np.zeros((NC, V, NU, NV, NB), np.uint32)
            ecat = np.zeros((NC, V, NU, NV), np.float64)
            edges = d["bin_edges_keV"]
        y[i] = d["counts_total"].transpose(1, 2, 0)
        ycat[:, i] = d["counts_cat"].transpose(0, 2, 3, 1)
        icat[:, i] = d["ideal_cat"].transpose(0, 2, 3, 1)
        ecat[:, i] = d["edep_cat"]
        nev.append(d["n_events"])
        if abs(d["theta_deg"] - angles[i]) > 1e-6:
            print(f"  WARNING: {f} theta={d['theta_deg']} != config angle {angles[i]}")
        if not np.allclose(d["bin_edges_keV"], edges):
            print(f"  WARNING: {f} bin edges differ from first view")

    I0 = None
    I0_ideal = None
    I0_events = 0
    if os.path.exists(flat_file):
        d = read_view(flat_file)
        I0 = d["counts_total"].transpose(1, 2, 0).astype(np.float64)
        I0_ideal = d["ideal_cat"][CAT_NAMES.index("primary")].transpose(1, 2, 0).astype(np.float64)
        I0_events = d["n_events"]
        if nev[0] and I0_events:
            I0 = I0 * (nev[0] / I0_events)
            I0_ideal = I0_ideal * (nev[0] / I0_events)
        print(f"flat field: {I0_events} events -> I0 per view-equivalent")
    else:
        print("WARNING: no flat.dat — I0 filled from view 0 (UNRELIABLE)")
        I0 = y[0].astype(np.float64)
        I0_ideal = icat[CAT_NAMES.index("primary"), 0].astype(np.float64)

    rng = np.random.default_rng(args.dark_seed)
    dio = cfg.get("detector_io", {})
    bias = float(dio.get("bias", 10.0))
    read_sigma = float(dio.get("read_sigma", 2.0))
    dark_rate = float(dio.get("dark_rate_per_s", 1.0))
    exposure = float(cfg.get("exposure_s", 0.1))
    dark = bias + rng.poisson(dark_rate * exposure, size=(NU, NV)) \
        + rng.normal(0.0, read_sigma, size=(NU, NV))
    dark = dark.astype(np.float32)

    npz = {
        "y": y,
        "bin_edges_keV": edges,
        "angles_deg": angles,
        "n_events": np.array(nev, np.int64),
        "I0": I0.astype(np.float32),
        "I0_bin": I0.mean(axis=(0, 1)),
        "I0_ideal": I0_ideal.astype(np.float32),
        "dark": dark,
    }
    for c, name in enumerate(CAT_NAMES):
        npz[f"y_{name}"] = ycat[c]
        npz[f"ideal_{name}"] = icat[c]
        npz[f"edep_{name}"] = ecat[c]

    npz_path = os.path.join(out, "dataset.npz")
    np.savez_compressed(npz_path, **npz)

    meta = geometry_meta(cfg, angles)
    for i, f in enumerate(files):
        meta["views"][i]["n_events"] = int(nev[i])
    meta["files"] = {
        "views": [os.path.basename(f) for f in files],
        "flat": os.path.basename(flat_file) if os.path.exists(flat_file) else None,
        "dataset": os.path.basename(npz_path),
    }
    with open(os.path.join(out, "views_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    tot = int(y.sum())
    print(f"dataset: {npz_path}")
    print(f"  y {y.shape}, {tot} binned events; "
          f"primary={int(ycat[0].sum())} scatter={int(ycat[1].sum())} "
          f"brems={int(ycat[2].sum())} fluor={int(ycat[3].sum())}")
    print(f"  metadata: {os.path.join(out, 'views_meta.json')}")


if __name__ == "__main__":
    main()
