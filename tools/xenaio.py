#!/usr/bin/env python3
import json
import os
import numpy as np

CAT_NAMES = ["primary", "scatter", "brems", "fluor", "other"]

DEFAULT_WEDGE = [
    {"type": "box", "name": "pmma",  "material": "G4_PLEXIGLASS", "half_mm": [10, 40, 40], "pos_mm": [-30, 0, 0]},
    {"type": "box", "name": "water", "material": "G4_WATER",      "half_mm": [10, 40, 40], "pos_mm": [-10, 0, 0]},
    {"type": "box", "name": "alum",  "material": "G4_Al",         "half_mm": [10, 40, 40], "pos_mm": [ 10, 0, 0]},
    {"type": "box", "name": "iron",  "material": "G4_Fe",         "half_mm": [2.5, 40, 40], "pos_mm": [ 22.5, 0, 0]},
]

DEFAULT_MATERIALS = {
    "G4_WATER":      {"formula": "H2O", "density_g_cm3": 1.0},
    "G4_PLEXIGLASS": {"formula": "C5H8O2", "density_g_cm3": 1.19},
    "G4_Al":         {"formula": "Al", "density_g_cm3": 2.699},
    "G4_Fe":         {"formula": "Fe", "density_g_cm3": 7.874},
}


def load_config(path):
    with open(path) as f:
        cfg = json.load(f)
    if not cfg.get("phantom"):
        cfg["phantom"] = DEFAULT_WEDGE
    if not cfg.get("materials"):
        cfg["materials"] = DEFAULT_MATERIALS
    return cfg


def view_angles(cfg):
    v = cfg["views"]
    if v.get("angles_deg"):
        return np.asarray(v["angles_deg"], float)
    n, a0, a1 = v["n"], v["start_deg"], v["stop_deg"]
    full = abs(a1 - a0) >= 359.999
    step = (a1 - a0) / (n if full else n - 1)
    return np.array([a0 + i * step for i in range(n)])


def out_dir_of(cfg, cfg_path):
    d = cfg.get("out_dir", "out")
    if os.path.isabs(d):
        return d
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(cfg_path)), "..", d))


def read_view(path):
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:8] != b"XENADAT1":
        raise ValueError(f"{path}: bad magic {buf[:8]!r}")
    off = 8
    ints = np.frombuffer(buf, np.int32, 9, off); off += 36
    dbls = np.frombuffer(buf, np.float64, 9, off); off += 72
    nev = int(np.frombuffer(buf, np.uint64, 1, off)[0]); off += 8
    ver, kind, idx, nb, nu, nv, ncat, blur, pc = (int(x) for x in ints)
    edges = np.frombuffer(buf, np.float64, nb + 1, off).copy(); off += 8 * (nb + 1)
    cT = np.frombuffer(buf, np.uint32, nb * nu * nv, off).reshape(nb, nu, nv).copy(); off += 4 * nb * nu * nv
    cC = np.frombuffer(buf, np.uint32, ncat * nb * nu * nv, off).reshape(ncat, nb, nu, nv).copy(); off += 4 * ncat * nb * nu * nv
    iC = np.frombuffer(buf, np.uint32, ncat * nb * nu * nv, off).reshape(ncat, nb, nu, nv).copy(); off += 4 * ncat * nb * nu * nv
    eC = np.frombuffer(buf, np.float64, ncat * nu * nv, off).reshape(ncat, nu, nv).copy()
    return dict(
        version=ver, kind=kind, view_idx=idx, nb=nb, nu=nu, nv=nv, ncat=ncat,
        energy_blur=bool(blur), photon_counting=bool(pc),
        theta_deg=dbls[0], sdd_mm=dbls[1], sod_mm=dbls[2], pitch_mm=dbls[3],
        thick_mm=dbls[4], exposure_s=dbls[5], spot_mm=dbls[6],
        res_pct=dbls[7], res_eref_keV=dbls[8], n_events=nev,
        bin_edges_keV=edges, counts_total=cT, counts_cat=cC,
        ideal_cat=iC, edep_cat=eC,
    )


def spectrum_grid(cfg):
    s = cfg["spectrum"]
    t = s.get("type", "kVp")
    if t == "mono":
        return np.array([s["energy_keV"]]), np.array([1.0])
    if t == "file":
        rows = []
        with open(s["path"]) as f:
            for line in f:
                line = line.split("#")[0].strip()
                if not line:
                    continue
                a, b = line.split()[:2]
                rows.append((float(a), float(b)))
        e, w = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        return e, w / w.sum()
    kvp, lines, filt = s.get("kVp", 120.0), s.get("lines", True), s.get("filter_al_mm", 2.5)
    e = np.arange(5.0, kvp, 1.0)
    w = (kvp - e) / e
    if filt > 0:
        et = np.array([10., 15., 20., 30., 40., 50., 60., 80., 100., 150.])
        mt = np.array([26.23, 7.955, 3.441, 1.128, 0.5685, 0.3681, 0.2778, 0.2018, 0.1704, 0.1378])
        mu = np.interp(np.log(e), np.log(et), np.log(mt))
        mu = np.where(e < et[0], mt[0] * (e / et[0]) ** -3.0, np.exp(mu))
        w = w * np.exp(-mu * 2.699 * filt / 10.0)
    if lines and kvp > 69.5:
        wc = w.sum()
        e = np.append(e, [59.32, 67.24])
        w = np.append(w, [0.18 * wc, 0.06 * wc])
    return e, w / w.sum()
