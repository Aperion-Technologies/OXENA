import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import TAG_NAMES, ground_truth, mu, spectrum
from .noise import dark_frame

MAGIC = b"XENSHRD1"
HIT_DTYPE = np.dtype([("e_true", "<f4"), ("e_smeared", "<f4"),
                      ("u", "<u2"), ("v", "<u2"), ("view", "<u2"),
                      ("tag", "u1"), ("flags", "u1")])


def default_exe() -> str:
    here = Path(__file__).resolve().parent
    for cand in (here.parent.parent / "SIM" / "build" / "xena",
                 here.parent / "SIM" / "build" / "xena"):
        if cand.exists():
            return str(cand)
    return "xena"


def read_shard(path: str):
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != MAGIC:
        raise ValueError(f"{path}: bad magic")
    off = 8
    def i32():
        nonlocal off
        v = int.from_bytes(data[off:off + 4], "little", signed=True); off += 4
        return v
    def i64():
        nonlocal off
        v = int.from_bytes(data[off:off + 8], "little", signed=True); off += 8
        return v
    mode = i32()
    n_slots = i32()
    n_u, n_v, n_bins, n_tags = i32(), i32(), i32(), i32()
    n_hits = i64()
    view_ids = [i32() for _ in range(n_slots)]
    n_events = [i64() for _ in range(n_slots)]
    n_counts = n_slots * n_v * n_u * n_bins * n_tags
    counts = np.frombuffer(data[off:off + 4 * n_counts], dtype="<i4").copy()
    off += 4 * n_counts
    counts = counts.reshape(n_slots, n_v, n_u, n_bins, n_tags)
    hits = np.empty(0, dtype=HIT_DTYPE)
    if n_hits > 0:
        hits = np.frombuffer(data[off:off + 16 * n_hits], dtype=HIT_DTYPE).copy()
    return {
        "mode": mode, "n_slots": n_slots,
        "n_u": n_u, "n_v": n_v, "n_bins": n_bins, "n_tags": n_tags,
        "view_ids": np.array(view_ids, dtype=np.int64),
        "n_events": np.array(n_events, dtype=np.int64),
        "counts": counts, "hits": hits,
    }


def run_scan(cfg, out_dir: str, exe: str = None, workers: int = 4,
             keep_shards: bool = False, skip_sim: bool = False,
             skip_gt: bool = False, log=print):
    import h5py

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    exe = exe or default_exe()
    n_views = cfg.scan.n_views
    det = cfg.detector

    spec_path = out / "spectrum.csv"
    if cfg.source.type == "spectrum":
        spec = spectrum.tube(cfg.source.kvp, filtration_mm=cfg.source.filtration_mm)
        mask = spec[0] >= min(cfg.bin_edges_kev)
        spec = spec[:, mask]
        spectrum.write_csv(spec, str(spec_path))
    else:
        spec = spectrum.mono(cfg.source.energy_kev)
    cfg.write_json(str(out / "config.json"), spectrum_file="spectrum.csv")
    meta = cfg.meta()
    meta["source"]["mean_energy_kev"] = spectrum.mean_energy(spec)

    y = np.zeros((n_views, det.n_v, det.n_u, cfg.n_bins, len(TAG_NAMES)), dtype=np.int64)
    i0 = np.zeros((det.n_v, det.n_u, cfg.n_bins, len(TAG_NAMES)), dtype=np.int64)
    hits = []
    n_events_per_view = np.zeros(n_views, dtype=np.int64)

    if not skip_sim:
        t0 = time.time()
        workers = max(1, min(workers, n_views))
        bounds = np.linspace(0, n_views, workers + 1, dtype=int)
        procs = []
        for k in range(workers):
            a, b = int(bounds[k]), int(bounds[k + 1])
            if a == b:
                continue
            shard = out / f"shard_{k}"
            cmd = [exe, "--config", str(out / "config.json"), "--mode", "scan",
                   "--out", str(shard), "--slots", f"{a}:{b}"]
            log(f"[runner] launching shard {k}: views {a}:{b}")
            procs.append((k, a, b, subprocess.Popen(cmd, cwd=str(out))))
        flat_proc = subprocess.Popen(
            [exe, "--config", str(out / "config.json"), "--mode", "flat",
             "--out", str(out / "flat")], cwd=str(out))
        procs.append((-1, 0, 0, flat_proc))

        failed = []
        for k, a, b, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((k, rc))
        if failed:
            raise RuntimeError(f"Geant4 shard(s) failed: {failed}")
        log(f"[runner] simulation done in {time.time() - t0:.1f}s")

        for k, a, b, _ in procs:
            if k < 0:
                continue
            sh = read_shard(str(out / f"shard_{k}.bin"))
            for s, vid in enumerate(sh["view_ids"]):
                y[vid] += sh["counts"][s]
                n_events_per_view[vid] += sh["n_events"][s]
            if sh["hits"].size:
                hits.append(sh["hits"])
        fl = read_shard(str(out / "flat.bin"))
        i0[...] = fl["counts"][0]
        log(f"[runner] flat: {fl['n_events'][0]} primaries, "
            f"mean {i0[..., 0, :].sum() / max(1, fl['n_events'][0]):.4f} counts/primary")
        hits = np.concatenate(hits) if hits else np.empty(0, dtype=HIT_DTYPE)
    else:
        log("[runner] skip_sim: re-assembling from existing shards")
        for k in range(1000):
            p = out / f"shard_{k}.bin"
            if not p.exists():
                break
            sh = read_shard(str(p))
            for s, vid in enumerate(sh["view_ids"]):
                y[vid] += sh["counts"][s]
                n_events_per_view[vid] += sh["n_events"][s]
            if sh["hits"].size:
                hits.append(sh["hits"])
        fl = read_shard(str(out / "flat.bin"))
        i0[...] = fl["counts"][0]
        hits = np.concatenate(hits) if hits else np.empty(0, dtype=HIT_DTYPE)

    rng = np.random.default_rng(cfg.seed + 1)
    dark = dark_frame((det.n_v, det.n_u), cfg.n_bins, cfg.dark_rate_per_s,
                      cfg.read_noise_counts, cfg.exposure_time_s, rng)

    ds_path = out / "dataset.h5"
    with h5py.File(ds_path, "w") as h5:
        h5.create_dataset("y", data=y, compression="gzip", shuffle=True)
        h5.create_dataset("I0", data=i0, compression="gzip", shuffle=True)
        h5.create_dataset("dark", data=dark, compression="gzip", shuffle=True)
        h5.create_dataset("n_events_per_view", data=n_events_per_view)
        if hits.size:
            h5.create_dataset("hits", data=hits, compression="gzip", shuffle=True)

        g = h5.create_group("geometry")
        poses = cfg.poses()
        g.create_dataset("theta_deg", data=[p["theta_deg"] for p in poses])
        g.create_dataset("source_pos_mm", data=[p["source_pos_mm"] for p in poses])
        g.create_dataset("source_dir", data=[p["source_dir"] for p in poses])
        g.create_dataset("detector_center_mm",
                         data=[p["detector_center_mm"] for p in poses])
        g.create_dataset("detector_u_axis_mm",
                         data=[p["detector_u_axis_mm"] for p in poses])
        g.create_dataset("detector_v_axis_mm",
                         data=[p["detector_v_axis_mm"] for p in poses])
        g.create_dataset("detector_normal_mm",
                         data=[p["detector_normal_mm"] for p in poses])
        g.attrs["sod_mm"] = cfg.scan.sod_mm
        g.attrs["sdd_mm"] = cfg.scan.sdd_mm
        g.attrs["psf_sigma_px"] = cfg.psf_sigma_px
        g.attrs["exposure_time_s"] = cfg.exposure_time_s
        g.attrs["focal_radius_mm"] = cfg.source.focal_radius_mm

        h5.attrs["meta"] = json.dumps(meta, indent=1)
        h5.attrs["xena_version"] = "0.1.0"

        if not skip_gt:
            gt = h5.create_group("gt")
            e_grid = np.unique(np.round(np.concatenate(
                [cfg.bin_centers_kev, np.linspace(5, max(cfg.bin_edges_kev), 60)]), 3))
            tab = ground_truth.mu_tables(cfg, e_grid)
            gg = gt.create_group("mu")
            gg.create_dataset("energy_keV", data=e_grid)
            gg.attrs["source"] = mu.MU_SOURCE
            gg.attrs["mu_over_rho_units"] = "cm^2/g"
            gg.attrs["mu_mm_units"] = "1/mm"
            for m, t in tab.items():
                gm = gg.create_group(m)
                gm.create_dataset("mu_over_rho", data=t["mu_over_rho"])
                gm.create_dataset("mu_mm", data=t["mu_mm"])
                gm.attrs["density_g_cm3"] = t["density_g_cm3"]
                gm.attrs["elements"] = json.dumps(t["elements"])

            sino = ground_truth.sinogram_bins(cfg, spec if cfg.source.type == "spectrum" else None)
            gt.create_dataset("sinogram_line_integral", data=sino.astype(np.float32))
            gt.attrs["sinogram_units"] = "dimensionless (integral of mu_eff dl)"
            gt.attrs["sinogram_row"] = "central detector row (v = n_v // 2)"
            gt.attrs["sinogram_mu"] = ("spectrum-weighted effective mu per bin"
                                       if cfg.source.type == "spectrum"
                                       else "bin-centre energies")
            if cfg.source.type == "spectrum":
                poly = ground_truth.polychromatic_projection(cfg, spec)
                gt.create_dataset("line_integral_polychromatic",
                                  data=poly.astype(np.float32))
                gt.attrs["poly_description"] = (
                    "-ln(sum_b f_b exp(-p_b)): forward model of the primary "
                    "channel integrated over all energy bins")

            dens, midx, origin, voxel_mm, names = ground_truth.voxelise(cfg, n=64)
            gt.create_dataset("density_g_cm3", data=dens.astype(np.float32))
            gt.create_dataset("material_index", data=midx)
            gt.create_dataset("material_index_origin_mm", data=np.asarray(origin, dtype=float))
            gt.create_dataset("material_index_voxel_mm", data=np.asarray(voxel_mm, dtype=float))
            gt.attrs["material_names"] = json.dumps(names)

    log(f"[runner] dataset written: {ds_path}")
    return str(ds_path)


def cleanup_shards(out_dir: str):
    for p in Path(out_dir).glob("shard_*.bin"):
        p.unlink()
    for p in Path(out_dir).glob("shard_*.meta.json"):
        p.unlink()
