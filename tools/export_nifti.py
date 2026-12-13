#!/usr/bin/env python3
import argparse
import gzip
import os
import struct
import sys

import numpy as np

DT_UINT8 = 2
DT_FLOAT32 = 16

PALETTE = [(0, 0, 0), (43, 43, 43), (224, 43, 43), (43, 98, 224),
           (224, 139, 43), (139, 107, 43), (43, 178, 98), (148, 60, 176),
           (60, 176, 176), (176, 176, 60)]
FALLBACK_FOV_MM = 6600.0


def material_names(dat_dir):
    p = os.path.join(dat_dir, "analyzed", "gt_materials.txt")
    if os.path.isfile(p):
        names = [s.strip() for s in open(p).read().splitlines() if s.strip()]
        if names:
            return names
    return ["vacuum", "Air", "CopperMetal", "ElectronicsMix", "Steel", "Wood"]


def build_header(shape, dtype_code, bitpix, pixdim, srow, descrip,
                 cal_max, cal_min):
    h = bytearray(352)
    struct.pack_into("<i", h, 0, 348)
    struct.pack_into("<h", h, 40, len(shape))
    dims = [int(n) for n in shape] + [1] * (7 - len(shape))
    for i, n in enumerate(dims):
        struct.pack_into("<h", h, 42 + 2 * i, n)
    struct.pack_into("<h", h, 68, 0)
    struct.pack_into("<h", h, 70, dtype_code)
    struct.pack_into("<h", h, 72, bitpix)
    struct.pack_into("<f", h, 76, 1.0)
    pix = [float(p) for p in pixdim] + [1.0] * (7 - len(pixdim))
    for i, p in enumerate(pix):
        struct.pack_into("<f", h, 80 + 4 * i, p)
    struct.pack_into("<f", h, 108, 352.0)
    struct.pack_into("<f", h, 112, 1.0)
    struct.pack_into("<f", h, 116, 0.0)
    struct.pack_into("<f", h, 124, float(cal_max))
    struct.pack_into("<f", h, 128, float(cal_min))
    b = descrip.encode("ascii")[:80]
    h[148:148 + len(b)] = b
    struct.pack_into("<h", h, 252, 0)
    struct.pack_into("<h", h, 254, 1)
    for r, row in enumerate(srow):
        for c, v in enumerate(row):
            struct.pack_into("<f", h, 280 + 16 * r + 4 * c, float(v))
    h[344:348] = b"n+1\x00"
    h[123] = 2
    return bytes(h)


def write_nii(path, vol, dtype_code, np_dtype, bitpix, pixdim, srow, descrip):
    data = vol.astype(np_dtype, copy=False)
    hdr = build_header(vol.shape, dtype_code, bitpix, pixdim, srow, descrip,
                       float(np.nanmax(vol)), float(np.nanmin(vol)))
    with gzip.open(path, "wb", compresslevel=6) as f:
        f.write(hdr)
        f.write(data.tobytes(order="F"))
    return os.path.getsize(path)


def read_back(path):
    with gzip.open(path, "rb") as f:
        blob = f.read()
    hdr = blob[:348]
    sizeof = struct.unpack_from("<i", hdr, 0)[0]
    ndim = struct.unpack_from("<h", hdr, 40)[0]
    shape = tuple(struct.unpack_from("<h", hdr, 42 + 2 * i)[0] for i in range(ndim))
    datatype = struct.unpack_from("<h", hdr, 70)[0]
    pixdim = [struct.unpack_from("<f", hdr, 80 + 4 * i)[0] for i in range(3)]
    srow = [list(struct.unpack_from("<4f", hdr, 280 + 16 * r)) for r in range(3)]
    magic = hdr[344:348]
    np_dtype = np.uint8 if datatype == DT_UINT8 else np.float32
    n = int(np.prod(shape)) if shape else 1
    arr = np.frombuffer(blob[352:352 + n * np.dtype(np_dtype).itemsize],
                        dtype=np_dtype).reshape(shape, order="F")
    return dict(sizeof=sizeof, shape=shape, datatype=datatype, pixdim=pixdim,
                srow=srow, magic=magic, array=arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dat_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--vols", default="all",
                    help="all or comma-separated: att,rho,mat,bins")
    args = ap.parse_args()
    d = os.path.join(args.dat_dir, "analyzed", "recon3d")
    os.path.isdir(d) or sys.exit(f"no {d} — run Analyzer/volume_recon.jl first")
    out = args.out or d

    att = None
    att_name = None
    for cand, label in (("B2_vol.npy", "B2"), ("mu_eff_vol.npy", "mu_eff")):
        p = os.path.join(d, cand)
        if os.path.isfile(p):
            att = np.load(p, allow_pickle=False)
            att_name = label
            break
    if att is None:
        sys.exit(f"no B2_vol.npy / mu_eff_vol.npy in {d}")
    rho = np.load(os.path.join(d, "rho_vol.npy"), allow_pickle=False) \
        if os.path.isfile(os.path.join(d, "rho_vol.npy")) else None
    mat = np.load(os.path.join(d, "mat_vol.npy"), allow_pickle=False) \
        if os.path.isfile(os.path.join(d, "mat_vol.npy")) else None
    bins = np.load(os.path.join(d, "mu_bin_vol.npy"), allow_pickle=False) \
        if os.path.isfile(os.path.join(d, "mu_bin_vol.npy")) else None
    zmm = np.load(os.path.join(d, "z_mm.npy"), allow_pickle=False) \
        if os.path.isfile(os.path.join(d, "z_mm.npy")) else None
    vox = None
    if os.path.isfile(os.path.join(d, "voxel_mm.npy")):
        v = np.load(os.path.join(d, "voxel_mm.npy"), allow_pickle=False)
        vox = float(np.ravel(v)[0])

    Nx, Ny, Nz = att.shape
    if vox is None:
        vox = FALLBACK_FOV_MM / Nx
    dz = float(zmm[1] - zmm[0]) if zmm is not None and len(zmm) > 1 else 8.0
    z0 = float(zmm[0]) if zmm is not None else -(Nz - 1) / 2 * dz
    x0 = -(Nx - 1) / 2 * vox
    y0 = -(Ny - 1) / 2 * vox
    pixdim = (vox, vox, dz)
    srow = [[vox, 0, 0, x0], [0, vox, 0, y0], [0, 0, dz, z0]]

    names = material_names(args.dat_dir)
    nmat = len(names) - 1

    want = set(args.vols.split(",")) if args.vols != "all" else {"att", "rho", "mat"}
    os.makedirs(out, exist_ok=True)
    written = []

    if "att" in want:
        p = os.path.join(out, f"recon3d_{att_name}.nii.gz")
        n = write_nii(p, att, DT_FLOAT32, np.float32, 32, pixdim, srow,
                      f"XENA stage-4 {att_name} volume (1/mm)")
        written.append((p, n))
    if "rho" in want and rho is not None:
        p = os.path.join(out, "recon3d_rho.nii.gz")
        n = write_nii(p, rho, DT_FLOAT32, np.float32, 32, pixdim, srow,
                      "XENA stage-4 density estimate (g/cm^3)")
        written.append((p, n))
    if "mat" in want and mat is not None:
        m = np.clip(mat.astype(np.int32), 0, nmat).astype(np.uint8)
        p = os.path.join(out, "recon3d_mat.nii.gz")
        n = write_nii(p, m, DT_UINT8, np.uint8, 8, pixdim, srow,
                      "XENA stage-4 material map (label 0..5)")
        written.append((p, n))
    if "bins" in want and bins is not None:
        p = os.path.join(out, "recon3d_bins.nii.gz")
        pix4 = (vox, vox, dz, 1.0)
        srow4 = [r[:] for r in srow]
        n = write_nii(p, bins, DT_FLOAT32, np.float32, 32, pix4, srow4,
                      "XENA stage-4 per-energy-bin mu volumes")
        written.append((p, n))

    colors = os.path.join(out, "recon3d_colors.txt")
    with open(colors, "w") as f:
        f.write("#number label R G B A\n")
        for i, name in enumerate(names):
            r, g, b = PALETTE[i % len(PALETTE)]
            f.write(f"{i} {name} {r} {g} {b} 1\n")
    written.append((colors, os.path.getsize(colors)))

    for p, n in written:
        if p.endswith(".nii.gz"):
            back = read_back(p)
            src = _match_source(p, d, att_name, att, rho, mat, bins, nmat)
            ok = (back["sizeof"] == 348 and back["magic"] == b"n+1\x00"
                  and back["shape"] == src.shape
                  and np.array_equal(back["array"], src))
            print(f"{os.path.basename(p)}: {n / 1e6:.1f} MB, "
                  f"shape={back['shape']}, roundtrip {'OK' if ok else 'FAILED'}")
            ok or sys.exit(f"roundtrip validation failed for {p}")
        else:
            print(f"{os.path.basename(p)}: {n} bytes")

    print(f"\ngrid: {Nx}x{Ny}x{Nz} @ {vox:.1f}x{vox:.1f}x{abs(dz):.1f} mm, "
          f"z from {z0:.0f} to {z0 + (Nz - 1) * dz:.0f} mm")
    print("3D Slicer: Add Data -> select the .nii.gz files")
    print("  attenuation: Volume Rendering module (rotate/zoom/windowing)")
    print("  material map: Volumes module -> LabelMap + color table recon3d_colors.txt")


def _match_source(p, d, att_name, att, rho, mat, bins, nmat):
    base = os.path.basename(p)
    if base == f"recon3d_{att_name}.nii.gz":
        return att
    if base == "recon3d_rho.nii.gz":
        return rho
    if base == "recon3d_mat.nii.gz":
        return np.clip(mat.astype(np.int32), 0, nmat).astype(np.uint8)
    if base == "recon3d_bins.nii.gz":
        return bins
    raise ValueError(p)


if __name__ == "__main__":
    main()
