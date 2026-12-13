#!/usr/bin/env python3
import ctypes
import ctypes.util
import numpy as np
import json
import os
import glob

_LIB_PATHS = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "..", "SIM", "xena_lib", "build", "libxena_analysis.dylib"),
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "..", "SIM", "xena_lib", "build", "libxena_analysis.so"),
    "libxena_analysis.dylib",
    "libxena_analysis.so",
    "/usr/local/lib/libxena_analysis.so",
    "/usr/lib/libxena_analysis.so",
]


class XenaConfig(ctypes.Structure):
    _fields_ = [
        ("nu", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("nb", ctypes.c_int32),
        ("pitch_mm", ctypes.c_double),
        ("sdd_mm", ctypes.c_double),
        ("sod_mm", ctypes.c_double),
        ("bin_edges_kev", ctypes.c_double * 16),
        ("bin_low", ctypes.c_int32),
        ("bin_high", ctypes.c_int32),
    ]


class XenaFrame(ctypes.Structure):
    _fields_ = [
        ("counts", ctypes.POINTER(ctypes.c_uint32)),
        ("theta_deg", ctypes.c_double),
        ("view_idx", ctypes.c_int32),
        ("n_events", ctypes.c_uint64),
    ]


class XenaResults(ctypes.Structure):
    _fields_ = [
        ("json_report", ctypes.c_char_p),
        ("png_t_path", ctypes.c_char_p),
        ("png_roi_path", ctypes.c_char_p),
        ("n_views_used", ctypes.c_int32),
        ("r_value", ctypes.c_double),
        ("r_snr", ctypes.c_double),
        ("t_center", ctypes.c_double),
        ("t_edge", ctypes.c_double),
        ("object_pixels", ctypes.c_int32),
        ("total_pixels", ctypes.c_int32),
        ("roi_R", ctypes.c_double * 16),
        ("roi_T", ctypes.c_double * 16),
        ("roi_material", ctypes.c_char * 24 * 16),
    ]


class XenaLib:

    def __init__(self, nu=320, nv=340, nb=4, pitch_mm=16.0,
                 sdd_mm=1600000.0, sod_mm=800000.0,
                 bin_edges=None, bin_low=1, bin_high=3):
        self._lib = self._load()
        if not self._lib:
            raise RuntimeError("Cannot find libxena_analysis. "
                               "Run: cd SIM/xena_lib/build && make")

        self._setup_signatures()

        cfg = XenaConfig()
        cfg.nu = nu
        cfg.nv = nv
        cfg.nb = nb
        cfg.pitch_mm = pitch_mm
        cfg.sdd_mm = sdd_mm
        cfg.sod_mm = sod_mm
        if bin_edges:
            for i, e in enumerate(bin_edges[:16]):
                cfg.bin_edges_kev[i] = float(e)
        cfg.bin_low = bin_low
        cfg.bin_high = bin_high

        self._an = self._lib.xena_create(ctypes.byref(cfg))
        if not self._an:
            raise RuntimeError("Failed to create analyzer")

        self.nu, self.nv, self.nb = nu, nv, nb

    def _load(self):
        for path in _LIB_PATHS:
            if os.path.exists(path):
                return ctypes.CDLL(path)
        p = ctypes.util.find_library("xena_analysis")
        if p:
            return ctypes.CDLL(p)
        return None

    def _setup_signatures(self):
        lib = self._lib
        lib.xena_create.restype = ctypes.c_void_p
        lib.xena_create.argtypes = [ctypes.POINTER(XenaConfig)]

        lib.xena_destroy.restype = None
        lib.xena_destroy.argtypes = [ctypes.c_void_p]

        lib.xena_set_flat.restype = ctypes.c_int
        lib.xena_set_flat.argtypes = [ctypes.c_void_p,
                                      ctypes.POINTER(ctypes.c_uint32),
                                      ctypes.c_uint64]

        lib.xena_add_frame.restype = ctypes.c_int
        lib.xena_add_frame.argtypes = [ctypes.c_void_p,
                                       ctypes.POINTER(XenaFrame)]

        lib.xena_ready.restype = ctypes.c_bool
        lib.xena_ready.argtypes = [ctypes.c_void_p]

        lib.xena_required_frames.restype = ctypes.c_int
        lib.xena_required_frames.argtypes = [ctypes.c_void_p]

        lib.xena_set_min_frames.restype = None
        lib.xena_set_min_frames.argtypes = [ctypes.c_void_p, ctypes.c_int]

        lib.xena_analyze.restype = ctypes.c_int
        lib.xena_analyze.argtypes = [ctypes.c_void_p, ctypes.c_char_p]

        lib.xena_get_results.restype = ctypes.POINTER(XenaResults)
        lib.xena_get_results.argtypes = [ctypes.c_void_p]

        lib.xena_get_json.restype = ctypes.c_char_p
        lib.xena_get_json.argtypes = [ctypes.c_void_p]

        lib.xena_reset.restype = None
        lib.xena_reset.argtypes = [ctypes.c_void_p]

        lib.xena_last_error.restype = ctypes.c_char_p
        lib.xena_last_error.argtypes = [ctypes.c_void_p]


    def set_flat(self, counts: np.ndarray, n_events: int):
        c = np.ascontiguousarray(counts, dtype=np.uint32)
        rc = self._lib.xena_set_flat(self._an, c.ctypes.data_as(
            ctypes.POINTER(ctypes.c_uint32)), int(n_events))
        if rc != 0:
            raise RuntimeError(f"set_flat failed: {self.last_error}")

    def add_frame(self, counts: np.ndarray, theta_deg: float,
                  view_idx: int, n_events: int):
        c = np.ascontiguousarray(counts, dtype=np.uint32)
        f = XenaFrame()
        f.counts = c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        f.theta_deg = theta_deg
        f.view_idx = view_idx
        f.n_events = int(n_events)
        n = self._lib.xena_add_frame(self._an, ctypes.byref(f))
        if n < 0:
            raise RuntimeError(f"add_frame failed: {self.last_error}")
        return n

    @property
    def ready(self) -> bool:
        return self._lib.xena_ready(self._an)

    @property
    def n_frames_needed(self) -> int:
        return self._lib.xena_required_frames(self._an)

    def set_min_frames(self, n: int):
        self._lib.xena_set_min_frames(self._an, n)

    def analyze(self, output_dir: str = None) -> dict:
        out = output_dir.encode() if output_dir else None
        rc = self._lib.xena_analyze(self._an, out)
        if rc != 0:
            raise RuntimeError(f"analyze failed: {self.last_error}")

        json_str = self._lib.xena_get_json(self._an)
        result = json.loads(json_str.decode()) if json_str else {}

        res_ptr = self._lib.xena_get_results(self._an)
        if res_ptr:
            res = res_ptr.contents
            result["_n_views"] = res.n_views_used
            result["_r_value"] = res.r_value
            result["_r_snr"] = res.r_snr
            result["_t_center"] = res.t_center
            result["_t_edge"] = res.t_edge

        return result

    def reset(self):
        self._lib.xena_reset(self._an)

    @property
    def last_error(self) -> str:
        err = self._lib.xena_last_error(self._an)
        return err.decode() if err else ""

    def __del__(self):
        if hasattr(self, '_an') and self._an:
            self._lib.xena_destroy(self._an)



def analyze_dat_dir(dat_dir: str, output_dir: str = None) -> dict:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from xenaio import read_view

    flat = read_view(os.path.join(dat_dir, "flat.dat"))
    files = sorted(glob.glob(os.path.join(dat_dir, "view_*.dat")))
    views = [read_view(f) for f in files]

    nu, nv, nb = flat["nu"], flat["nv"], flat["nb"]
    bin_edges = flat["bin_edges_kev"]

    lib = XenaLib(nu=nu, nv=nv, nb=nb, pitch_mm=flat["pitch_mm"],
                  sdd_mm=flat["sdd_mm"], sod_mm=flat["sod_mm"],
                  bin_edges=bin_edges, bin_low=1, bin_high=3)

    lib.set_flat(flat["counts_total"], flat["n_events"])

    for vw in views:
        lib.add_frame(vw["counts_total"], vw["theta_deg"],
                      vw["view_idx"], vw["n_events"])

    out = output_dir or os.path.join(dat_dir, "analyzed", "clib")
    os.makedirs(out, exist_ok=True)
    result = lib.analyze(out)
    return result



if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("dat_dir", nargs="?", default=None)
    args = ap.parse_args()

    if args.dat_dir:
        print(f"Analyzing {args.dat_dir}...")
        r = analyze_dat_dir(args.dat_dir)
        print(f"R = {r.get('_r_value', 'N/A')}, "
              f"T = {r.get('_t_center', 'N/A')}")
        if "material_global" in r:
            print(f"Material: {r['material_global']}")
        print(json.dumps(r, indent=2, default=str)[:2000])
    else:
        print("Usage: python3 tools/xena_lib.py <dat_dir>")
        print("")
        print("Running self-test...")
        NU, NV, NB = 64, 64, 4
        lib = XenaLib(nu=NU, nv=NV, nb=NB, bin_low=1, bin_high=3)

        flat = np.random.poisson(1000, (NB, NU, NV)).astype(np.uint32)
        lib.set_flat(flat, 1000000)

        for view in range(4):
            frame = flat.copy().astype(np.float64)
            frame[:, 20:44, 20:44] *= 0.3
            frame = np.random.poisson(frame).astype(np.uint32)
            n = lib.add_frame(frame, view * 90.0, view, 500000)
            print(f"  frame {view} added ({n}/{lib.n_frames_needed})")

        result = lib.analyze("/tmp/xena_py_test")
        print(f"\nR = {result.get('_r_value'):.4f}")
        print(f"T = {result.get('_t_center'):.4f}")
        print(f"Material: {result.get('material_global')}")
        print(f"\nJSON: {json.dumps(result, indent=2, default=str)[:500]}")
