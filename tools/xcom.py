#!/usr/bin/env python3
import json
import math
import os
import sys

import numpy as np

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "xcom_cache")
LOW_HIGH_SPLIT_KEV = 500.0

_E = [10., 15., 20., 30., 40., 50., 60., 80., 100., 150., 200.]
_BUILTIN = {
    "H2O":    [5.329, 1.676, 0.8104, 0.3757, 0.2678, 0.2269, 0.2048, 0.1837, 0.1707, 0.1504, 0.1369],
    "C5H8O2": [3.406, 1.081, 0.7523, 0.3324, 0.2415, 0.2058, 0.1866, 0.1619, 0.1482, 0.1310, 0.1214],
    "Al":     [26.23, 7.955, 3.441, 1.128, 0.5685, 0.3681, 0.2778, 0.2018, 0.1704, 0.1378, 0.1223],
    "Fe":     [170.6, 57.08, 25.68, 8.176, 3.629, 1.958, 1.205, 0.5952, 0.3717, 0.1964, 0.1460],
    "Ti":     [233.0, 78.6, 27.40, 9.000, 4.100, 2.336, 1.434, 0.7404, 0.4573, 0.2249, 0.1625],
    "air":    [4.972, 1.734, 0.7753, 0.3766, 0.2430, 0.1778, 0.1393, 0.09369, 0.07046, 0.04054, 0.02876],
}

_EMEV = [400., 500., 600., 800., 1000., 1250., 1500., 2000., 3000., 4000., 5000., 6000.,
         8000., 10000., 12000., 15000., 18000., 20000., 25000., 30000., 35000., 40000.]
_BUILTIN_MEV = {
    "Fe":   [0.0930, 0.0841, 0.0772, 0.0678, 0.0599, 0.0532, 0.0488, 0.0445, 0.0404, 0.0378, 0.0363, 0.0353, 0.0340, 0.0318, 0.0328, 0.0342, 0.0355, 0.0363, 0.0379, 0.0393, 0.0406, 0.0418],
    "Cu":   [0.0922, 0.0838, 0.0767, 0.0673, 0.0600, 0.0534, 0.0492, 0.0450, 0.0413, 0.0394, 0.0382, 0.0373, 0.0361, 0.0342, 0.0355, 0.0373, 0.0389, 0.0400, 0.0421, 0.0440, 0.0457, 0.0473],
    "C":    [0.1015, 0.0920, 0.0837, 0.0713, 0.0637, 0.0568, 0.0518, 0.0445, 0.0342, 0.0301, 0.0279, 0.0264, 0.0248, 0.0238, 0.0241, 0.0245, 0.0249, 0.0252, 0.0258, 0.0263, 0.0268, 0.0272],
    "O":    [0.1017, 0.0922, 0.0839, 0.0715, 0.0639, 0.0570, 0.0520, 0.0447, 0.0344, 0.0303, 0.0281, 0.0266, 0.0250, 0.0240, 0.0243, 0.0247, 0.0251, 0.0254, 0.0260, 0.0265, 0.0270, 0.0274],
    "Si":   [0.0985, 0.0891, 0.0810, 0.0692, 0.0618, 0.0550, 0.0502, 0.0432, 0.0337, 0.0299, 0.0279, 0.0266, 0.0251, 0.0245, 0.0249, 0.0255, 0.0261, 0.0265, 0.0273, 0.0280, 0.0287, 0.0293],
    "Al":   [0.0996, 0.0903, 0.0821, 0.0700, 0.0614, 0.0547, 0.0499, 0.0429, 0.0333, 0.0295, 0.0275, 0.0262, 0.0248, 0.0241, 0.0245, 0.0251, 0.0256, 0.0260, 0.0268, 0.0275, 0.0281, 0.0287],
    "H2O":  [0.1060, 0.0966, 0.0879, 0.0748, 0.0670, 0.0598, 0.0545, 0.0469, 0.0364, 0.0320, 0.0296, 0.0280, 0.0262, 0.0251, 0.0225, 0.0229, 0.0232, 0.0235, 0.0240, 0.0245, 0.0250, 0.0254],
}
_source = {"provider": "builtin-approx"}


def _interp(E, vals, q):
    E = np.asarray(E, float)
    vals = np.asarray(vals, float)
    return np.exp(np.interp(np.log(np.maximum(q, 1e-3)), np.log(E), np.log(vals)))


def _xraydb_mu(formula, energies):
    import xraydb
    E = np.atleast_1d(np.asarray(energies, float)) * 1e3
    try:
        return np.atleast_1d(np.asarray(xraydb.mu_elam(formula, E, kind="total"), float))
    except Exception:
        return np.atleast_1d(np.asarray(xraydb.material_mu(formula, E), float))


def _lowE_lookup(formula, q):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"{formula.replace('/', '_')}.json")
    if os.path.exists(cache):
        with open(cache) as f:
            d = json.load(f)
        tol = 1e-6
        if d["E"][0] - tol <= q.min() and q.max() <= d["E"][-1] + tol:
            _source["provider"] = d.get("provider", "cache")
            return _interp(d["E"], d["mu"], q)

    try:
        mu = _xraydb_mu(formula, q)
        E, vals, provider = q.tolist(), np.asarray(mu).tolist(), "xraydb"
    except Exception:
        if formula not in _BUILTIN:
            raise ValueError(
                f"no mu/rho data for '{formula}' (install xraydb: pip install xraydb)")
        E, vals, provider = _E, _BUILTIN[formula], "builtin-approx"

    with open(cache, "w") as f:
        json.dump({"formula": formula, "E": E, "mu": vals, "provider": provider}, f)
    _source["provider"] = provider
    return _interp(E, vals, q)


def _mev_lookup(formula, q):
    if formula not in _BUILTIN_MEV:
        raise ValueError(
            f"no MeV mu/rho table for '{formula}' — add it to _BUILTIN_MEV "
            f"in tools/xcom.py (NIST XCOM values)")
    _source["provider"] = "builtin-approx-mev"
    return _interp(_EMEV, _BUILTIN_MEV[formula], q)


def mu_over_rho(formula, energies_kev):
    q = np.atleast_1d(np.asarray(energies_kev, float))
    out = np.empty_like(q)
    hi = q > LOW_HIGH_SPLIT_KEV
    if hi.any():
        out[hi] = _mev_lookup(formula, q[hi])
    if (~hi).any():
        out[~hi] = _lowE_lookup(formula, q[~hi])
    return out


def provider():
    return _source["provider"]


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: python3 tools/xcom.py formula E_keV [E_keV ...]")
        sys.exit(1)
    m = mu_over_rho(sys.argv[1], [float(x) for x in sys.argv[2:]])
    for e, v in zip(sys.argv[2:], m):
        print(f"{sys.argv[1]:10s} {float(e):9.1f} keV  mu/rho = {v:10.4g} cm^2/g  [{provider()}]")
