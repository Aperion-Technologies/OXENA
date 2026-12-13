import math

import numpy as np

from . import mu
from .materials import get as mat_get


def _ray_aabb(o, d, c, h):
    lo, hi = np.asarray(c) - np.asarray(h), np.asarray(c) + np.asarray(h)
    t0, t1 = -np.inf, np.inf
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if not (lo[i] <= o[i] <= hi[i]):
                return None
            continue
        a, b = (lo[i] - o[i]) / d[i], (hi[i] - o[i]) / d[i]
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
    if t0 >= t1 or t1 <= 0:
        return None
    return [max(t0, 0.0), t1]


def _ray_sphere(o, d, c, r):
    oc = np.asarray(o) - np.asarray(c)
    b = float(np.dot(oc, d))
    disc = b * b - float(np.dot(oc, oc)) + r * r
    if disc < 0:
        return None
    s = np.sqrt(disc)
    t0, t1 = -b - s, -b + s
    if t1 <= 0:
        return None
    return [max(t0, 0.0), t1]


def _ray_cyl_z(o, d, c, r, hz):
    ox, oy = o[0] - c[0], o[1] - c[1]
    dx, dy = d[0], d[1]
    a = dx * dx + dy * dy
    if a < 1e-14:
        if ox * ox + oy * oy > r * r:
            return None
        t0, t1 = -np.inf, np.inf
    else:
        b = 2 * (ox * dx + oy * dy)
        cc = ox * ox + oy * oy - r * r
        disc = b * b - 4 * a * cc
        if disc < 0:
            return None
        s = np.sqrt(disc)
        t0, t1 = (-b - s) / (2 * a), (-b + s) / (2 * a)
    z0, z1 = c[2] - hz, c[2] + hz
    if abs(d[2]) < 1e-12:
        if not (z0 <= o[2] <= z1):
            return None
    else:
        ta, tb = (z0 - o[2]) / d[2], (z1 - o[2]) / d[2]
        if ta > tb:
            ta, tb = tb, ta
        t0, t1 = max(t0, ta), min(t1, tb)
    if t0 >= t1 or t1 <= 0:
        return None
    return [max(t0, 0.0), t1]


def prim_interval(prim, o, d):
    if prim.type == "box":
        return _ray_aabb(o, d, prim.center, 0.5 * np.asarray(prim.size))
    if prim.type == "sphere":
        return _ray_sphere(o, d, prim.center, prim.radius_mm)
    if prim.type == "cylinder":
        return _ray_cyl_z(o, d, prim.center, prim.radius_mm, 0.5 * prim.height_mm)
    raise ValueError(f"unknown primitive type {prim.type}")


def _subtract(seg, iv):
    out = []
    for a, b in seg:
        if iv is None or b <= iv[0] or a >= iv[1]:
            out.append([a, b])
            continue
        if a < iv[0]:
            out.append([a, iv[0]])
        if b > iv[1]:
            out.append([iv[1], b])
    return out


def material_path_lengths(prims, o, d):
    ivs = []
    for i, p in enumerate(prims):
        iv = prim_interval(p, o, d)
        if iv is not None:
            ivs.append((i, p, iv))
    paths = {}
    for i, p, iv in ivs:
        seg = [list(iv)]
        for j, _, ivj in ivs:
            if j > i:
                seg = _subtract(seg, ivj)
        length = sum(b - a for a, b in seg)
        if length > 0:
            paths[p.material] = paths.get(p.material, 0.0) + length
    return paths


def line_integral(paths, e_kev, mu_mm_table):
    p = 0.0
    for m, length in paths.items():
        p += length * mu_mm_table[m]
    return p


def sinogram(cfg, mu_mm_table, n_v_row=None):
    det = cfg.detector
    n_views = cfg.scan.n_views
    if n_v_row is None:
        n_v_row = det.n_v // 2
    v_center = (n_v_row - (det.n_v - 1) / 2.0) * det.pixel_pitch_mm
    u_centers = (np.arange(det.n_u) - (det.n_u - 1) / 2.0) * det.pixel_pitch_mm

    sod, sdd = cfg.scan.sod_mm, cfg.scan.sdd_mm
    det_x = sdd - sod

    sino = np.zeros((n_views, det.n_u))
    for vi, a in enumerate(cfg.scan.angles_deg):
        t = np.radians(a)
        ct, st = math.cos(t), math.sin(t)
        src = np.array([-sod * ct, -sod * st, 0.0])
        for ui, uu in enumerate(u_centers):
            px = det_x * ct - uu * st
            py = det_x * st + uu * ct
            pz = v_center
            o = src
            dv = np.array([px, py, pz]) - src
            d = dv / np.linalg.norm(dv)
            paths = material_path_lengths(cfg.prims, o, d)
            sino[vi, ui] = line_integral(paths, None, mu_mm_table)
    return sino


def voxelise(cfg, n=64, margin_mm=5.0):
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for p in cfg.prims:
        c = np.asarray(p.center)
        if p.type == "box":
            ext = 0.5 * np.asarray(p.size)
        elif p.type == "cylinder":
            ext = np.array([p.radius_mm, p.radius_mm, 0.5 * p.height_mm])
        else:
            ext = np.array([p.radius_mm] * 3)
        lo, hi = np.minimum(lo, c - ext), np.maximum(hi, c + ext)
    lo -= margin_mm
    hi += margin_mm
    axes = [np.linspace(lo[i], hi[i], n) for i in range(3)]
    x, y, z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    pts = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)

    names = cfg.materials_needed()
    name_to_idx = {m: i for i, m in enumerate(names)}
    idx = np.full(len(pts), -1, dtype=np.int8)
    for p in cfg.prims:
        c = np.asarray(p.center)
        if p.type == "box":
            ext = 0.5 * np.asarray(p.size)
            inside = np.all(np.abs(pts - c) <= ext + 1e-9, axis=1)
        elif p.type == "sphere":
            inside = np.linalg.norm(pts - c, axis=1) <= p.radius_mm + 1e-9
        else:
            rh = np.linalg.norm(pts[:, :2] - c[:2], axis=1)
            inside = (rh <= p.radius_mm + 1e-9) & (np.abs(pts[:, 2] - c[2]) <= 0.5 * p.height_mm + 1e-9)
        idx[inside] = name_to_idx[p.material]

    density = np.zeros(len(pts))
    for m, i in name_to_idx.items():
        dens = mat_get(m)["density_g_cm3"]
        density[idx == i] = dens

    shape3 = (n, n, n)
    density = density.reshape(shape3)
    idx = idx.reshape(shape3)
    density = np.transpose(density, (2, 1, 0))
    idx = np.transpose(idx, (2, 1, 0))
    voxel_mm = (hi - lo) / (n - 1)
    return density, idx, lo, voxel_mm, names


def mu_tables(cfg, e_kev):
    out = {}
    for m in cfg.materials_needed():
        mat = mat_get(m)
        out[m] = {
            "mu_over_rho": np.asarray(mu.mu_over_rho(mat["elements"], e_kev)),
            "mu_mm": np.asarray(mu.mu_mm(mat["elements"], mat["density_g_cm3"], e_kev)),
            "density_g_cm3": mat["density_g_cm3"],
            "elements": dict(mat["elements"]),
        }
    return out


def effective_mu_mm_bins(cfg, spec=None):
    edges = np.asarray(cfg.bin_edges_kev, dtype=float)
    nb = len(edges) - 1
    out = {}
    for m in cfg.materials_needed():
        mat = mat_get(m)
        muv = np.zeros(nb)
        if spec is not None:
            e, p = np.asarray(spec[0], float), np.asarray(spec[1], float)
            mu_full = np.asarray(mu.mu_over_rho(mat["elements"], e)) \
                * mat["density_g_cm3"] * 0.1
            for b in range(nb):
                sel = (e >= edges[b]) & (e <= edges[b + 1])
                w = np.trapezoid(p[sel], e[sel]) if sel.sum() > 1 else 0.0
                if w > 0:
                    muv[b] = (np.trapezoid(p[sel] * mu_full[sel], e[sel]) / w)
                else:
                    muv[b] = float(mu.mu_mm(mat["elements"], mat["density_g_cm3"],
                                            0.5 * (edges[b] + edges[b + 1])))
        else:
            centers = 0.5 * (edges[:-1] + edges[1:])
            muv = np.asarray(mu.mu_mm(mat["elements"], mat["density_g_cm3"], centers))
        out[m] = muv
    return out


def sinogram_bins(cfg, spec=None):
    tabs = effective_mu_mm_bins(cfg, spec)
    nb = cfg.n_bins
    sino = np.zeros((cfg.scan.n_views, cfg.detector.n_u, nb))
    for b in range(nb):
        table = {m: float(t[b]) for m, t in tabs.items()}
        sino[..., b] = sinogram(cfg, table)
    return sino


def polychromatic_projection(cfg, spec):
    edges = np.asarray(cfg.bin_edges_kev, dtype=float)
    e, p = np.asarray(spec[0], float), np.asarray(spec[1], float)
    f = np.zeros(cfg.n_bins)
    for b in range(cfg.n_bins):
        sel = (e >= edges[b]) & (e <= edges[b + 1])
        if sel.sum() > 1:
            f[b] = np.trapezoid(p[sel], e[sel])
    f = f / max(f.sum(), 1e-12)
    sino = sinogram_bins(cfg, spec)
    return -np.log(np.clip(np.sum(f * np.exp(-sino), axis=-1), 1e-12, None))
