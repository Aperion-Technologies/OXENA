#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

XENA_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(XENA_ROOT, ".venv", "bin", "python")
JULIA = "julia"
GEANT4_SH = os.path.expanduser("~/geant4-v11.5.0-install/bin/geant4.sh")
ANALYZER = os.path.join(XENA_ROOT, "Analyzer")


def modify_config(base, param, value):
    cfg = json.loads(json.dumps(base))
    if param == "views":
        cfg["views"] = {"n": int(value), "start_deg": 0.0, "stop_deg": 360.0}
    elif param == "dose":
        cfg["n_primaries_per_view"] = int(value)
        cfg["n_primaries_flat"] = max(int(value) * 2, 100000)
    elif param == "distance":
        sod = float(value)
        gap = base.get("_gap_mm", 3800.0)
        cfg["sod_mm"] = sod
        cfg["sdd_mm"] = sod + gap
    elif param == "blur":
        cfg["source_spot_mm"] = float(value)
    elif param == "spectrum":
        if isinstance(value, str) and value.endswith(".txt"):
            cfg["spectrum"] = {"type": "file", "path": value}
        else:
            cfg["spectrum"] = {"type": "kVp", "kVp": float(value), "lines": True,
                               "filter_al_mm": 2.5}
    elif param == "scatter":
        sod = float(value)
        cfg["sod_mm"] = sod
        cfg["sdd_mm"] = sod + 3800.0
    else:
        raise ValueError(f"unknown sweep param: {param}")
    return cfg


def run_pipeline(dat_dir, config_path, n_views_override=None):
    env = dict(os.environ)
    env["VK_ICD_FILENAMES"] = "/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json"

    cmds = [
        [PY, os.path.join(XENA_ROOT, "tools", "pack_dataset.py"), config_path],
        [PY, os.path.join(XENA_ROOT, "tools", "ground_truth.py"), config_path],
        [JULIA, "--project=.", "flat_dark_correction.jl", dat_dir],
        [JULIA, "--project=.", "linear_integrals.jl", dat_dir],
        [JULIA, "--project=.", "reconstruction.jl", dat_dir,
         "--solver", "mlem", "--iters", "30"],
        [JULIA, "--project=.", "nonimaging_analysis.jl", dat_dir,
         "--bootstrap", "0"],
    ]

    for cmd in cmds:
        cwd = ANALYZER if cmd[0] == JULIA else XENA_ROOT
        r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True,
                           timeout=600)
        if r.returncode != 0:
            print(f"  FAILED: {' '.join(cmd[:4])}...")
            print(f"  stderr: {r.stderr[-300:]}")
            return False
    return True


def sweep_point(base_config, param, value, out_base, idx):
    tag = f"{param}_{value}"
    out_dir = os.path.join(out_base, tag)
    cfg = modify_config(base_config, param, value)

    cfg_path = os.path.join(out_base, f"{tag}.json")
    os.makedirs(out_base, exist_ok=True)
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)

    dat_dir = os.path.join(out_dir, "scan")
    os.makedirs(dat_dir, exist_ok=True)
    macro = os.path.join(out_base, f"{tag}.mac")
    r = subprocess.run([PY, os.path.join(XENA_ROOT, "tools", "make_macro.py"),
                        cfg_path, "-o", macro], capture_output=True, text=True)
    if r.returncode != 0:
        return None

    env = f"source {GEANT4_SH} && "
    r = subprocess.run(f"{env}cd {XENA_ROOT} && "
                       f"./SIM/build/xena {os.path.abspath(macro)}",
                       shell=True, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        print(f"  MC failed: {r.stderr[-200:]}")
        return None

    ok = run_pipeline(dat_dir, cfg_path)
    if not ok:
        return None

    from validate import validate
    try:
        metrics = validate(dat_dir, cfg_path)
    except Exception as e:
        print(f"  validation error: {e}")
        return None

    shutil.rmtree(dat_dir, ignore_errors=True)

    return {"param": param, "value": value, "idx": idx, **metrics}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base config JSON")
    ap.add_argument("--param", required=True,
                    choices=["views", "dose", "distance", "blur", "spectrum", "scatter"])
    ap.add_argument("--values", required=True, help="comma-separated values")
    ap.add_argument("--out", default=None, help="output dir")
    args = ap.parse_args()

    base = json.load(open(args.base))
    values = [v.strip() for v in args.values.split(",")]
    out_base = args.out or f"out_sweep_{args.param}"
    os.makedirs(out_base, exist_ok=True)

    if args.param in ("views", "dose"):
        values = [int(v) for v in values]
    elif args.param in ("distance", "blur"):
        values = [float(v) for v in values]

    results = []
    for i, val in enumerate(values):
        print(f"\n{'='*50}")
        print(f"SWEEP {args.param} = {val}  ({i+1}/{len(values)})")
        print(f"{'='*50}")
        t0 = time.time()
        r = sweep_point(base, args.param, val, out_base, i)
        dt = time.time() - t0
        if r is not None:
            r["time_s"] = round(dt, 1)
            results.append(r)
            print(f"  -> RMSE={r.get('rmse_mu', 'N/A'):.4f}  "
                  f"SSIM={r.get('ms_ssim', 'N/A'):.3f}  "
                  f"IoU={r.get('iou_segmentation', 'N/A'):.3f}  "
                  f"({dt:.0f}s)")
        else:
            print(f"  -> FAILED ({dt:.0f}s)")

    if results:
        print(f"\n{'='*60}")
        print(f"SWEEP SUMMARY: {args.param}")
        print(f"{'='*60}")
        print(f"{'value':>12s} {'RMSE':>10s} {'MS-SSIM':>8s} {'IoU':>8s} "
              f"{'d':>6s} {'time':>6s}")
        print("-" * 60)
        for r in results:
            print(f"{r['value']:>12} {r.get('rmse_mu', 0):>10.4f} "
                  f"{r.get('ms_ssim', 0):>8.3f} {r.get('iou_segmentation', 0):>8.3f} "
                  f"{r.get('detection_dprime', 0):>6.1f} {r.get('time_s', 0):>6.0f}")

        with open(os.path.join(out_base, "sweep_results.json"), "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n-> {out_base}/sweep_results.json")

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            xs = [r["value"] for r in results]
            for ax, (key, title) in zip(axes, [
                    ("rmse_mu", "RMSE (μ)"), ("ms_ssim", "MS-SSIM"),
                    ("iou_segmentation", "IoU (segmentation)"),
                    ("detection_dprime", "d' (detection)")]):
                ys = [r.get(key, np.nan) for r in results]
                ax.plot(xs, ys, "o-")
                ax.set_xlabel(args.param)
                ax.set_ylabel(title)
                ax.set_title(f"{title} vs {args.param}")
            fig.tight_layout()
            fig.savefig(os.path.join(out_base, "sweep_summary.png"), dpi=120)
            print(f"-> {out_base}/sweep_summary.png")
        except ImportError:
            pass


if __name__ == "__main__":
    main()
