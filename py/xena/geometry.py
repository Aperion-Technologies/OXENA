import copy
import json
import math
from dataclasses import dataclass, field

import numpy as np

from .materials import MATERIALS


@dataclass
class Prim:
    type: str = "box"
    center: tuple = (0.0, 0.0, 0.0)
    size: tuple = (10.0, 10.0, 10.0)
    radius_mm: float = 10.0
    height_mm: float = 20.0
    material: str = "water"
    density_g_cm3: float = -1.0

    def to_dict(self):
        d = {"type": self.type, "center": list(self.center), "material": self.material}
        if self.type == "box":
            d["size"] = list(self.size)
        elif self.type == "cylinder":
            d["radius_mm"] = self.radius_mm
            d["height_mm"] = self.height_mm
        elif self.type == "sphere":
            d["radius_mm"] = self.radius_mm
        if self.density_g_cm3 > 0:
            d["density_g_cm3"] = self.density_g_cm3
        return d


@dataclass
class Source:
    type: str = "spectrum"
    energy_kev: float = 100.0
    kvp: float = 120.0
    filtration_mm: tuple = ()
    focal_radius_mm: float = 0.4

    def to_dict(self, spectrum_file: str):
        d = {"type": self.type, "focal_radius_mm": self.focal_radius_mm}
        if self.type == "mono":
            d["energy_keV"] = self.energy_kev
        else:
            d["spectrum_file"] = spectrum_file
        return d


@dataclass
class Scan:
    n_views: int = 16
    start_deg: float = 0.0
    total_deg: float = 360.0
    sod_mm: float = 300.0
    sdd_mm: float = 450.0
    n_primaries_per_view: int = 25_000
    motion_subviews: int = 1

    @property
    def angles_deg(self) -> np.ndarray:
        if self.n_views == 1:
            return np.array([self.start_deg])
        step = self.total_deg / self.n_views
        return self.start_deg + np.arange(self.n_views) * step

    @property
    def motion_step_deg(self) -> float:
        if self.n_views <= 1:
            return self.total_deg
        return float(self.total_deg / self.n_views)

    def to_dict(self):
        return {
            "angles_deg": [float(a) for a in self.angles_deg],
            "sod_mm": self.sod_mm,
            "sdd_mm": self.sdd_mm,
            "n_primaries_per_view": int(self.n_primaries_per_view),
            "motion_subviews": int(self.motion_subviews),
            "motion_step_deg": self.motion_step_deg,
        }


@dataclass
class Detector:
    n_u: int = 64
    n_v: int = 64
    pixel_pitch_mm: float = 2.0
    thickness_mm: float = 3.0
    threshold_kev: float = 5.0
    fwhm_frac_at_ref: float = 0.07
    ref_kev: float = 662.0
    floor_frac: float = 0.0

    def to_dict(self):
        return {
            "n_u": self.n_u, "n_v": self.n_v,
            "pixel_pitch_mm": self.pixel_pitch_mm,
            "thickness_mm": self.thickness_mm,
            "threshold_keV": self.threshold_kev,
            "resolution": {
                "fwhm_frac_at_ref": self.fwhm_frac_at_ref,
                "ref_keV": self.ref_kev,
                "floor_frac": self.floor_frac,
            },
        }

    @property
    def panel_u_mm(self):
        return self.n_u * self.pixel_pitch_mm

    @property
    def panel_v_mm(self):
        return self.n_v * self.pixel_pitch_mm


@dataclass
class ScanConfig:
    source: Source = field(default_factory=Source)
    scan: Scan = field(default_factory=Scan)
    detector: Detector = field(default_factory=Detector)
    prims: list = field(default_factory=list)
    bin_edges_kev: tuple = (20.0, 40.0, 60.0, 80.0, 100.0, 120.0)
    tag_scope: str = "any"
    dump_hits: bool = True
    world_material: str = "G4_AIR"
    gdml_file: str = ""
    exposure_time_s: float = 1.0
    source_rate_per_s: float = 1e6
    dark_rate_per_s: float = 5.0
    read_noise_counts: float = 0.5
    psf_sigma_px: float = 0.0
    seed: int = 42

    @property
    def n_bins(self):
        return len(self.bin_edges_kev) - 1

    @property
    def bin_centers_kev(self):
        e = np.asarray(self.bin_edges_kev)
        return 0.5 * (e[:-1] + e[1:])

    def materials_needed(self):
        return sorted({p.material for p in self.prims})

    def materials_dict(self):
        out = {}
        for name in self.materials_needed():
            if name not in MATERIALS:
                raise KeyError(f"unknown material '{name}'")
            m = MATERIALS[name]
            d = {"elements": dict(m["elements"]),
                 "density_g_cm3": m["density_g_cm3"]}
            if m.get("nist"):
                d["nist"] = m["nist"]
            out[name] = d
        return out

    def to_dict(self, spectrum_file="spectrum.csv"):
        return {
            "world_material": self.world_material,
            "tag_scope": self.tag_scope,
            "dump_hits": self.dump_hits,
            "source": self.source.to_dict(spectrum_file),
            "scan": self.scan.to_dict(),
            "phantom": {
                "enabled": True,
                "gdml_file": self.gdml_file,
                "primitives": [p.to_dict() for p in self.prims],
            },
            "materials": self.materials_dict(),
            "detector": self.detector.to_dict(),
            "bin_edges_keV": [float(x) for x in self.bin_edges_kev],
        }

    def write_json(self, path, spectrum_file="spectrum.csv"):
        with open(path, "w") as f:
            json.dump(self.to_dict(spectrum_file), f, indent=2)

    def meta(self):
        return {
            "n_views": self.scan.n_views,
            "angles_deg": [float(a) for a in self.scan.angles_deg],
            "sod_mm": self.scan.sod_mm,
            "sdd_mm": self.scan.sdd_mm,
            "magnification": self.scan.sdd_mm / self.scan.sod_mm,
            "n_primaries_per_view": self.scan.n_primaries_per_view,
            "detector": {
                "n_u": self.detector.n_u, "n_v": self.detector.n_v,
                "pixel_pitch_mm": self.detector.pixel_pitch_mm,
                "panel_u_mm": self.detector.panel_u_mm,
                "panel_v_mm": self.detector.panel_v_mm,
                "threshold_keV": self.detector.threshold_kev,
                "fwhm_frac_at_ref": self.detector.fwhm_frac_at_ref,
                "ref_keV": self.detector.ref_kev,
                "psf_sigma_px": self.psf_sigma_px,
            },
            "source": {
                "type": self.source.type,
                "kvp": self.source.kvp if self.source.type != "mono" else self.source.energy_kev,
                "focal_radius_mm": self.source.focal_radius_mm,
                "filtration_mm": [list(x) for x in self.source.filtration_mm],
            },
            "bin_edges_keV": [float(x) for x in self.bin_edges_kev],
            "tag_names": ["primary", "scatter", "brems", "fluo", "other"],
            "tag_scope": self.tag_scope,
            "exposure_time_s": self.exposure_time_s,
            "source_rate_per_s": self.source_rate_per_s,
            "dark_rate_per_s": self.dark_rate_per_s,
            "read_noise_counts": self.read_noise_counts,
            "psf_sigma_px": self.psf_sigma_px,
            "seed": self.seed,
            "units": {
                "y/i0/hits": "integer counts", "geometry": "mm",
                "energy": "keV", "mu_over_rho": "cm^2/g", "mu_mm": "1/mm",
                "density": "g/cm^3",
            },
        }

    def poses(self):
        out = []
        for a in self.scan.angles_deg:
            t = math.radians(a)
            ct, st = math.cos(t), math.sin(t)
            sod, sdd = self.scan.sod_mm, self.scan.sdd_mm
            src = [-sod * ct, -sod * st, 0.0]
            det = [(sdd - sod) * ct, (sdd - sod) * st, 0.0]
            u_axis = [-st, ct, 0.0]
            v_axis = [0.0, 0.0, 1.0]
            normal = [ct, st, 0.0]
            out.append({
                "theta_deg": float(a),
                "source_pos_mm": src,
                "source_dir": [ct, st, 0.0],
                "detector_center_mm": det,
                "detector_u_axis_mm": u_axis,
                "detector_v_axis_mm": v_axis,
                "detector_normal_mm": normal,
                "sod_mm": sod, "sdd_mm": sdd,
            })
        return out


def preset(name: str) -> ScanConfig:
    phantom = [
        Prim(type="cylinder", center=(0, 0, 0), radius_mm=40.0, height_mm=60.0,
             material="water"),
        Prim(type="sphere", center=(12, 0, 0), radius_mm=8.0, material="aluminium"),
        Prim(type="sphere", center=(-15, 10, 0), radius_mm=6.0, material="iron"),
    ]
    if name == "smoke":
        return ScanConfig(
            source=Source(type="spectrum", kvp=120.0, focal_radius_mm=0.4),
            scan=Scan(n_views=16, n_primaries_per_view=500_000),
            detector=Detector(n_u=64, n_v=64, pixel_pitch_mm=2.0),
            prims=phantom, bin_edges_kev=(6, 20, 40, 60, 80, 100, 120),
        )
    if name == "quick":
        return ScanConfig(
            source=Source(type="spectrum", kvp=120.0, focal_radius_mm=0.4),
            scan=Scan(n_views=36, n_primaries_per_view=100_000),
            detector=Detector(n_u=96, n_v=96, pixel_pitch_mm=1.6),
            prims=phantom, bin_edges_kev=(6, 20, 40, 60, 80, 100, 120),
        )
    if name == "full":
        return ScanConfig(
            source=Source(type="spectrum", kvp=120.0, focal_radius_mm=0.4),
            scan=Scan(n_views=180, n_primaries_per_view=400_000),
            detector=Detector(n_u=128, n_v=128, pixel_pitch_mm=1.2),
            prims=phantom, bin_edges_kev=(6, 20, 40, 60, 80, 100, 120),
        )
    if name == "mono_test":
        return ScanConfig(
            source=Source(type="mono", energy_kev=80.0, focal_radius_mm=0.0),
            scan=Scan(n_views=8, n_primaries_per_view=50_000),
            detector=Detector(n_u=64, n_v=64, pixel_pitch_mm=2.0,
                              fwhm_frac_at_ref=0.07),
            prims=[phantom[0]], bin_edges_kev=(40, 100),
        )
    raise KeyError(f"unknown preset '{name}' (smoke|quick|full|mono_test)")
