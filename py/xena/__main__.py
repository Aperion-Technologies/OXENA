import argparse
import sys

from .geometry import preset
from .runner import run_scan
from .preview import preview, validate


def main(argv=None):
    ap = argparse.ArgumentParser(description="XENA data-gathering environment")
    ap.add_argument("--preset", default="smoke", help="smoke|quick|full|mono_test")
    ap.add_argument("--out", default="runs/smoke")
    ap.add_argument("--exe", default=None, help="path to the Geant4 xena binary")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--nprim", type=int, default=None, help="primaries per view")
    ap.add_argument("--views", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--skip-sim", action="store_true")
    ap.add_argument("--skip-gt", action="store_true")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args(argv)

    cfg = preset(args.preset)
    if args.nprim:
        cfg.scan.n_primaries_per_view = args.nprim
    if args.views:
        cfg.scan.n_views = args.views
    if args.seed is not None:
        cfg.seed = args.seed

    ds_path = run_scan(cfg, args.out, exe=args.exe, workers=args.workers,
                       skip_sim=args.skip_sim, skip_gt=args.skip_gt)
    if not args.no_preview:
        preview(ds_path)
        v = validate(ds_path)
        for k, r in v.items():
            print(f"[validate] {k}: corr={r['corr']:.4f}  "
                  f"mean_rel_err={r['mean_rel_err']:.3f}")
    print(f"[done] dataset: {ds_path}")
    return ds_path


if __name__ == "__main__":
    sys.exit(main())
