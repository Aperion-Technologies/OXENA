import numpy as np

try:
    import xraydb

    HAVE_XRAYDB = True
except ImportError:
    xraydb = None
    HAVE_XRAYDB = False

MU_SOURCE = "xraydb (Elam et al. tables, CXRO)" if HAVE_XRAYDB else "approx analytic fallback"

_ZA = {"H": (1, 1.008), "C": (6, 12.011), "N": (7, 14.007), "O": (8, 15.999),
       "Mg": (12, 24.305), "Al": (13, 26.982), "Si": (14, 28.086), "P": (15, 30.974),
       "Ca": (20, 40.078), "Fe": (26, 55.845), "Ni": (28, 58.693), "Cu": (29, 63.546),
       "Cr": (24, 51.996), "Zn": (30, 65.38), "Sn": (50, 118.71), "W": (74, 183.84),
       "Pb": (82, 207.2), "Ar": (18, 39.948)}
_NA = 6.02214076e23
_ME_KEV = 0.511


def _mu_over_rho_element_fallback(sym: str, e_kev):
    z, a = _ZA[sym]
    lam = e_kev / _ME_KEV
    s = ((1.0 + lam) / lam**2) * (2.0 * (1 + lam) / (1 + 2 * lam)
                                  - np.log(1 + 2 * lam) / lam) \
        + np.log(1 + 2 * lam) / (2 * lam) * (1 - 3.0 / (1 + 2 * lam) ** 2)
    sigma_kn = s * 6.652e-25
    ne = _NA * z / a
    mu_kn = ne * sigma_kn
    mu_pe = 1.2e-2 * (z / 10.0) ** 3.0 * (30.0 / e_kev) ** 2.8
    return mu_kn + mu_pe


def mu_over_rho_element(sym: str, e_kev):
    e = np.asarray(e_kev, dtype=float)
    if HAVE_XRAYDB:
        return np.asarray(xraydb.mu_elam(sym, e * 1000.0))
    return _mu_over_rho_element_fallback(sym, e)


def mu_over_rho(elements: dict, e_kev):
    e = np.asarray(e_kev, dtype=float)
    total = np.zeros_like(e, dtype=float)
    for sym, w in elements.items():
        total = total + w * mu_over_rho_element(sym, e)
    return total


def mu_mm(elements: dict, density_g_cm3: float, e_kev):
    return mu_over_rho(elements, e_kev) * density_g_cm3 * 0.1
