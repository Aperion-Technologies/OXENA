import numpy as np

from . import mu

ISOTOPES = {
    "Am241": 59.54,
    "Cd109": 22.1,
    "Co57": 122.1,
    "Ba133": 81.0,
    "Cs137": 661.66,
    "Co60": (1173.2, 1332.5),
    "Tc99m": 140.5,
}


def mono(energy_kev: float) -> np.ndarray:
    e = np.array([energy_kev, energy_kev * 1.0001])
    p = np.array([1.0, 1.0])
    return np.vstack([e, p])


def isotope(name: str) -> np.ndarray:
    en = ISOTOPES[name]
    if np.isscalar(en):
        return mono(float(en))
    e = np.array(sorted(en), dtype=float)
    p = np.ones_like(e)
    return np.vstack([e, p])


def tube(kvp: float, target_z: float = 74.0, filtration_mm=None,
         d_kev: float = 0.5, e_min: float = 5.0, inherent_mm_al: float = 1.5):
    e = np.arange(e_min, kvp, d_kev)
    pdf = target_z * (kvp - e) / e
    from .materials import get as mat_get
    filters = [("aluminium", inherent_mm_al)]
    if filtration_mm:
        filters += [(m, float(t)) for m, t in filtration_mm]
    for mat_name, t in filters:
        m = mat_get(mat_name)
        muv = mu.mu_over_rho(m["elements"], e) * m["density_g_cm3"]
        pdf = pdf * np.exp(-muv * t / 10.0)
    if pdf.sum() <= 0:
        raise ValueError("filtration kills the whole spectrum; check e_min")
    return np.vstack([e, pdf])


def write_csv(spec: np.ndarray, path: str):
    with open(path, "w") as f:
        f.write("# XENA spectrum: E_keV,pdf\n")
        for e, p in zip(spec[0], spec[1]):
            f.write(f"{e:.4f},{p:.6e}\n")


def sample(spec: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    e, p = spec[0], spec[1]
    cdf = np.cumsum(p)
    cdf = cdf / cdf[-1]
    r = rng.random(n)
    idx = np.searchsorted(cdf, r)
    idx = np.clip(idx, 1, len(e) - 1)
    c0, c1 = cdf[idx - 1], cdf[idx]
    t = np.where(c1 > c0, (r - c0) / np.maximum(c1 - c0, 1e-12), 0.0)
    return e[idx - 1] + t * (e[idx] - e[idx - 1])


def mean_energy(spec: np.ndarray) -> float:
    e, p = spec[0], spec[1]
    return float(np.sum(e * p) / np.sum(p))
