#!/usr/bin/env python3
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xenaio import load_config, view_angles, out_dir_of


def fmt(v):
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    d = cfg["detector"]
    L = []
    A = L.append

    A(f"# generated from {args.config} — do not edit by hand")
    A("/control/verbose 1")
    A("/run/verbose 1")
    if cfg.get("threads"):
        A(f"/run/numberOfThreads {int(cfg['threads'])}")
    A(f"/xena/seed {cfg.get('seed', 42)}")
    A(f"/xena/output/dir {out_dir_of(cfg, args.config)}")
    if cfg.get("prefix"):
        A(f"/xena/output/prefix {cfg['prefix']}")

    A(f"/xena/geometry/SDD {fmt(cfg['sdd_mm'])} mm")
    A(f"/xena/geometry/SOD {fmt(cfg['sod_mm'])} mm")
    if cfg.get("world_material"):
        A(f"/xena/world/material {cfg['world_material']}")
    A(f"/xena/detector/pixels {d['nu']} {d['nv']}")
    A(f"/xena/detector/pitch {fmt(d['pitch_mm'])} mm")
    A(f"/xena/detector/thickness {fmt(d['thickness_mm'])} mm")
    A(f"/xena/detector/material {d['material']}")
    A(f"/xena/detector/resolution {fmt(d.get('resolution_percent', 7.0))}")
    A(f"/xena/detector/resolutionRef {fmt(d.get('resolution_eref_keV', 662.0))} keV")
    A(f"/xena/detector/energyBlur {'true' if d.get('energy_blur', True) else 'false'}")

    A("/xena/bins/edges " + ",".join(fmt(b) for b in cfg["bins_keV"]))

    s = cfg["spectrum"]
    if s["type"] == "mono":
        A(f"/xena/spectrum/mono {fmt(s['energy_keV'])} keV")
    elif s["type"] == "file":
        A(f"/xena/spectrum/file {s['path']}")
    else:
        A(f"/xena/spectrum/kVp {fmt(s.get('kVp', 120.))} "
          f"{'true' if s.get('lines', True) else 'false'} {fmt(s.get('filter_al_mm', 2.5))}")

    A(f"/xena/source/spot {fmt(cfg.get('source_spot_mm', 0.0))} mm")
    src = cfg.get("source", {})
    if src.get("mode") and src["mode"] != "aimed":
        A(f"/xena/source/mode {src['mode']}")
    if src.get("cone_half_deg") is not None:
        A(f"/xena/source/coneHalfDeg {fmt(src['cone_half_deg'])}")
    A(f"/xena/exposure {fmt(cfg.get('exposure_s', 0.1))} s")
    A(f"/xena/nPrimaries {int(cfg['n_primaries_per_view'])}")
    A(f"/xena/nPrimariesFlat {int(cfg.get('n_primaries_flat', 0))}")
    A(f"/xena/scan/photonCounting {'true' if cfg.get('photon_counting', True) else 'false'}")
    A(f"/xena/scan/flatField {'true' if cfg.get('flat_field', True) else 'false'}")

    if cfg.get("gdml"):
        A(f"/xena/phantom/gdml {cfg['gdml']}")
    else:
        for p in cfg["phantom"]:
            m = p["material"]
            if p["type"] == "box":
                hx, hy, hz = p["half_mm"]
                x, y, z = p["pos_mm"]
                rot = p.get("rot_z_deg", 0.0)
                A(f"/xena/phantom/addBox {p['name']},{m},{fmt(hx)},{fmt(hy)},{fmt(hz)},"
                  f"{fmt(x)},{fmt(y)},{fmt(z)},{fmt(rot)}")
            elif p["type"] == "sphere":
                r = p["radius_mm"]
                x, y, z = p["pos_mm"]
                A(f"/xena/phantom/addSphere {p['name']},{m},{fmt(r)},"
                  f"{fmt(x)},{fmt(y)},{fmt(z)}")
            elif p["type"] == "cyl":
                r, hz = p["radius_mm"], p["halfz_mm"]
                x, y, z = p["pos_mm"]
                rot = p.get("rot_z_deg", 0.0)
                A(f"/xena/phantom/addCyl {p['name']},{m},{fmt(r)},{fmt(hz)},"
                  f"{fmt(x)},{fmt(y)},{fmt(z)},{fmt(rot)}")
            elif p["type"] == "tube":
                ri, ro, hz = p["rmin_mm"], p["radius_mm"], p["halfz_mm"]
                x, y, z = p["pos_mm"]
                rot = p.get("rot_z_deg", 0.0)
                A(f"/xena/phantom/addTube {p['name']},{m},{fmt(ri)},{fmt(ro)},{fmt(hz)},"
                  f"{fmt(x)},{fmt(y)},{fmt(z)},{fmt(rot)}")
            else:
                raise ValueError(f"unknown part type {p['type']}")

    angles = view_angles(cfg)
    A("/xena/views/angles " + ",".join(f"{a:.4f}" for a in angles))

    A("/xena/print")
    A("/xena/scan/run")

    text = "\n".join(L) + "\n"
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"macro written: {args.out} ({len(angles)} views)")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
