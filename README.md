# OXENA — Open source Geant4 X-ray CT data-gathering environment

![3d view](out_container_800m_prod/preview.png)

Full pipeline: **CAD/phantom → Geant4 Monte-Carlo scan → dataset of views + ground truth**.
Source and detector circle the object (circular cone-beam CT), every view is recorded
per **energy bin** with event-type tags for algorithm validation.

```
./run_scan.sh                     # full pipeline with configs/default_scan.json
./run_scan.sh configs/quick_scan.json   # fast low-statistics smoke test
```

Requirements: Geant4 ≥ 11 (tested 11.5, MT), CMake, C++17; Python 3 with
`numpy` + `matplotlib` (a `.venv` is created automatically by run_scan.sh;
`pip install xraydb` improves ground-truth accuracy — falls back to embedded
tables otherwise).



![3d view](out_container_800m_prod/analyzed/roi_rvalue/T_visualization.png)
## What you get (per scan)

| File | Content |
|---|---|
| `out/dataset.npz` | `y[view,u,v,bin]` binned counts (NaI/SiPM-style, 2–8 bins), per-category counts `y_primary/y_scatter/y_brems/y_fluor/y_other`, ideal incident-photon spectra `ideal_*`, deposited energies `edep_*`, flat field `I0` (per pixel per bin + `I0_bin`), `I0_ideal`, dark frame `dark` |
| `out/views_meta.json` | per-view geometry: θ, source/detector poses (object-fixed **and** rotating-gantry conventions), SDD/SOD, pitch, PSF/blur params, exposure, bin edges, spectrum, phantom & materials |
| `out/gt.npz` | ground truth: voxelized ρ(r) & material index, μ/ρ(E) tables (XCOM family), per-material path lengths, spectrum-weighted analytic `T_bin[view,u,v,bin]` and `L_bin = -ln T` |
| `out/measured.npz` | detector I/O stage: PSF + motion blur + Poisson + dark/bias/read-noise, flat/dark-corrected normalized projections |
| `out/preview.png` | sanity plots (views, sinogram, flat/dark, spectra) + MC-vs-analytic table |
| `out/view_XXX.dat`, `out/flat.dat` | raw binary per-view files (see format below) |
| `out/analyzed/recon3d/` | stage-4 3D output: per-bin mu volumes, basis volumes `B1_vol/B2_vol`, voxel material map `mat_vol`, density estimate `rho_vol`, `recon3d_report.txt`, `.nii.gz` exports for 3D Slicer |


![3d view](out_container_800m_prod/analyzed/roi_rvalue/roi_rvalue.png)
## Layout

```
SIM/           Geant4 C++ app (xena): geometry, source, NaI SD, scoring, scan loop
  xena.cc, construction.cc, physics.cc, primarygen.cc, spectrum.cc,
  sdetector.cc, actions.cc, scorestore.cc, messenger.cc
Analyzer/      Julia analysis stack (CPU/Vulkan-GPU)
  flat_dark_correction.jl (stage 1: I/O, line integrals, GPU runtime),
  linear_integrals.jl (stage 2: spectral basis decomposition),
  reconstruction.jl (stage 3: 2D slice solvers FBP/MLEM/OSEM/FISTA-TV),
  volume_recon.jl (stage 4: 3D volume + material map),
  detection.jl, nonimaging_analysis.jl, roi_rvalue.jl (projection-domain),
  shaders/ (Vulkan compute kernels)
configs/       scan configs (JSON): geometry, spectrum, bins, views, phantom, materials
tools/         make_macro.py, pack_dataset.py, ground_truth.py, xcom.py,
               simulate_detector.py, view.py, xenaio.py (shared reader),
               extract_gt.py (gt.npz -> .npy for Julia), view_recon3d.py (3D preview),
               export_nifti.py (recon3d -> .nii.gz for 3D Slicer / napari)
run_scan.sh    end-to-end driver
```

## Quick start

```bash
./run_scan.sh                          # ~3-6 min: build + 36 views + GT + plots
open out/preview.png                   # sanity images + MC vs analytic ratios
```

Then inspect the dataset:

```python
import numpy as np
ds = np.load("out/dataset.npz")
y, p, s = ds["y"], ds["y_primary"], ds["y_scatter"]   # (V,96,96,4) uint32
I0, dark = ds["I0"], ds["dark"]
gt = np.load("out/gt.npz")
rho, mu = gt["rho_grid"], gt["mu_over_rho"]            # 200^3 grid, (nmat,nE)
```

## 3D reconstruction (stage 4, `Analyzer/volume_recon.jl`)
![3d view](out_container_800m_prod/visualizations/3D_view.png)
Full-volume reconstruction + material map from the raw view files:

```bash
py/.venv/bin/python tools/extract_gt.py out_container_800m_prod   # gt.npz -> analyzed/*.npy
cd Analyzer && julia --project=. -t 8 volume_recon.jl ../out_container_800m_prod \
    --n 128 --iters 30 --eta 0.3
cd .. && py/.venv/bin/python tools/view_recon3d.py out_container_800m_prod
py/.venv/bin/python tools/export_nifti.py out_container_800m_prod
```

![3d view](out_container_800m_prod/analyzed/recon3d/recon3d_preview.png)
- `--solver tosem` (default): transmission-Poisson MLEM/OS-style solver on raw
  counts (model `c ~ Poisson(I0*exp(-Ax))`), the statistically correct
  estimator for photon-starved data where empty rays still carry information.
  Alternatives: `fista` (FISTA-TV on line integrals), `osem`, `mlem`, `fbp`.
- `--basis bins` (default): per-energy-bin volumes, then per-voxel NNLS
  spectral decomposition into photoelectric/Compton bases `B1/B2`.
  `--basis p_eff` reconstructs the broadband effective mu directly.
- Material classification: per-voxel nearest dictionary point
  `(alpha1, alpha2)*rho_nom` (or `mu_eff` point for `p_eff`), densities from
  the calibrated material table; outputs `mat_vol.npy`, `rho_vol.npy`.
- Validation vs `gt.npz` is printed and saved to
  `analyzed/recon3d/recon3d_report.txt`: per-voxel correlation, per-material
  IoU, confusion matrix, density RMSE.

Interactive 3D viewing (rotate/zoom) for the operator: `export_nifti.py`
writes `recon3d_B2.nii.gz`, `recon3d_rho.nii.gz`, `recon3d_mat.nii.gz`
(NIfTI-1, anisotropic 49.9 x 49.9 x 8.0 mm grid, mm world coordinates)
plus `recon3d_colors.txt`. Open the `.nii.gz` in free 3D Slicer:
attenuation volume -> Volume Rendering module (windowing, MPR, measuring);
material map -> Volumes module, set as LabelMap and load the color table.
`--vols bins` additionally exports the 4D per-energy-bin volume.

## Geometry conventions

- Simulation: source fixed at **(−SOD, 0, 0)**, detector center **(SDD−SOD, 0, 0)**,
  front face toward source; **the object rotates** by θ about +Z each view
  (physically identical to rotating the source+detector gantry).
- `views_meta.json` gives per view **both** conventions: the as-simulated
  object-fixed one (source/detector poses + `object_rotation_matrix`) and the
  equivalent rotating-gantry pose (source/detector rotated by −θ, object identity)
  ready for flat-panel cone-beam reconstruction.
- Pixels: u along +y, v along +z; pixel center
  `det_center + (u−(nu−1)/2)·pitch·u_axis + (v−(nv−1)/2)·pitch·v_axis`.

## Physics / scoring model

- `G4EmStandardPhysics_option4` + decay, 50 µm production cut, vacuum world.
- Source: mono / spectrum file / kVp tube (Kramers + W K-lines + Al filtration);
  focal-spot Gaussian blur. Two emission modes (`"source": {"mode": ...}`):
  - `aimed` (default, ideal): every photon targets a uniformly sampled point on
    the panel — no wasted primaries, fluence-agnostic (fast for algorithm R&D);
  - `cone` (realistic): divergent emission, uniform in solid angle inside a
    collimator cone around the beam axis (auto-sized to the panel face, or
    `cone_half_deg`). Photons can miss the panel; the flat field carries the
    true 1/r^2/obliquity profile and the flat-field correction normalizes it.
    Efficiency ~60% for the auto cone (rectangle-in-cone loss).
- Detector: box of scintillator material (default 3 mm NaI), sensitive detector
  accumulates **deposited energy per pixel per event**, binned at end-of-event with
  NaI-like energy blur (FWWH% ∝ √E, default 7 % @ 662 keV) → counts per bin.
- Event tags (per track, inherited by secondaries):
  `primary` (gun γ, no Compton/Rayleigh before scoring), `scatter` (gun γ after
  ≥1 scatter + their secondaries), `brems` (bremsstrahlung from the object),
  `fluor` (object-borne fluorescence; in-detector escape inherits the parent tag),
  `other` (annihilation, pair, …).
  `y` = measured (binned with response); `y_<cat>` = ground-truth decomposition
  (each category binned separately — sums may exceed `y` for mixed events);
  `ideal_<cat>` = incident photon counts **without** detector response.
- Flat field: extra run with phantom materials swapped to vacuum → `I0`;
  dark frame is synthesized (bias + dark current × exposure + read noise).

## Raw binary format (`view_XXX.dat`, little-endian)

```
char[8] "XENADAT1"
int32   version, kind(0=view,1=flat), viewIdx, nb, nu, nv, ncat(=5),
        energyBlur, photonCounting
float64 theta_deg, sdd_mm, sod_mm, pitch_mm, thick_mm, exposure_s,
        spot_mm, resPct, Eref_keV
uint64  nEvents
float64 binEdges[nb+1]                        (keV)
uint32  countsTotal[nb][nu][nv]               binned events (measured)
uint32  countsCat[ncat][nb][nu][nv]           ground-truth decomposition
uint32  idealCat[ncat][nb][nu][nv]            incident photons (no response)
float64 edepCat[ncat][nu][nv]                 summed keV
```
Index order in the files is C-order `[bin][u][v]`; the packer transposes to
dataset order `(view, u, v, bin)`.

## Scale & energy: matching the scan to the object

![3d view](out_container_800m_prod/visualizations/spectral_analysis.png)


The app **measures the object** from the CAD at load time and warns in the log if
the geometry can't image it:

- `WARNING ... reaches the detector front face` → source-detector gap too small
- `WARNING ... Source ... is INSIDE the object` → SOD smaller than the object radius

Two things must match the object, or views come out black:

1. **Geometry scale.** SDD/SOD and the panel size must fit the object: the panel
   covers the object shadow `object_size × SDD/SOD`, and `SDD − SOD` must exceed
   the object radius. Lab CT (SDD ~0.4 m) works for ~100 mm phantoms; a 6 m
   container needs cargo-scanner scale (see `configs/container_scan.json`:
   SOD 5 m, SDD 8.8 m, 16 mm × 270×290 pixels ≈ 4.3×4.6 m panel).
2. **Spectrum energy.** 120 kVp cannot penetrate 2×5 mm steel (T ~ 10⁻⁴).
   For containers use MeV (linac) spectra: `configs/spectrum_meV.txt`
   (file spectrum, 0.8–9 MeV) and MeV bins like [500, 1500, 3000, 5000, 9000] keV.

Example verified end-to-end with a 20-ft container CAD
(`cad/my_cad.gdml`, 6.06×2.44×2.59 m, nested volumes + materials):
`./run_scan.sh configs/container_quick.json` (fast check), then
`configs/container_scan.json` for production (24 views, 2M primaries each).


![3d view](out_container_800m_prod/visualizations/detector_views.png)

**Long standoff (0.8 km + 0.8 km, `configs/container_800m.json`)**: source at
800 m, detector 800 m past the object (SDD 1.6 km, near-parallel beam,
magnification 2.0, panel enlarged to 5.1×5.4 m). Verified: MC/analytic
1.03–1.38 per bin. Physics note: at this range the panel subtends ~0.4° from
the object, so scattered photons almost never reach it — the scatter fraction
drops from ~57% (5 m geometry) to ~0.006%: a standoff geometry is its own
anti-scatter collimator, and the image is essentially pure primary.
The GT ray sampler is distance-aware (samples only inside the object grid).

**Air & collimator**: the world is vacuum by default. `"world_material": "air"`
in the config (or `/xena/world/material air`) enables air attenuation/scatter —
but note MeV γ mean free path in air is ~150–270 m, so an 800+800 m air path
extinguishes the beam (~10⁻³–10⁻² transmission). No collimator is modeled:
the source is an ideal fan aimed at the panel (perfect collimation, zero head
leakage). A Pb collimator/aperture model can be added on request.

## Using your own CAD model

The MC side reads **GDML** (CAD with materials attached). Workflow:

1. **Export CAD → GDML.** Routes that work:
   - FreeCAD + the GDML/Geant4 workbench (export solids with materials),
   - FASTRAD / MCADS (STEP → GDML converters),
   - any tool that writes valid GDML (materials, densities, positions).
   Units note: on G4 11.5 the GDML `box x/y/z` and `tube z` are parsed as
   *full* dimensions; the app measures the real bounding box at load time
   anyway, so geometry sizing is automatic.
2. **Reference it in the config** and mirror the model as simple parts for the
   analytic ground truth (or skip the mirror and use only the MC data):
   ```json
   "gdml": "cad/my_model.gdml",
   "phantom": [ {"type": "tube", "name": "al_pipe", "material": "G4_Al",
                 "rmin_mm": 12, "radius_mm": 22, "halfz_mm": 40, "pos_mm": [0,0,0]},
                 {"type": "box", "name": "fe_insert", "material": "G4_Fe",
                 "half_mm": [6,6,6], "pos_mm": [0,0,0]} ]
   ```
   When `gdml` is set, the MC uses the CAD; the `phantom` parts feed only the
   ground-truth projector (`tools/ground_truth.py`). A complete runnable
   example: `cad/test_cad.gdml` + `configs/cad_scan.json`
   (`./run_scan.sh configs/cad_scan.json`).
3. **Check the fit**: the app computes the material bounding box, sizes the
   rotating hull and warns if the object reaches the detector panel
   (increase `sdd_mm`/`sod_mm` for big objects). The model should be roughly
   **centered on the rotation axis (origin)** — offset models still work, but
   CT geometry conventions assume the axis at origin.
4. Run: `./run_scan.sh configs/cad_scan.json` — output in `out_cad/`.

Verified: the `cad/test_cad.gdml` scan (Al pipe + Fe insert, 24 views) matches
the analytic ground truth at 0.94–1.06 per bin across all views
(same agreement as the built-in phantom).

Custom phantom parts (JSON, must not overlap): `box` (`half_mm`, `pos_mm`,
optional `rot_z_deg`), `sphere` (`radius_mm`), `cyl` (`radius_mm`, `halfz_mm`,
axis along Z), `tube` (`rmin_mm`, `radius_mm`, `halfz_mm`).
Materials: any NIST `G4_*` name (e.g. `G4_WATER`, `G4_PLEXIGLASS`, `G4_Ti`)
or custom `NaI`; add composition + density under `materials` for the ground truth.


![3d view](out_container_800m_prod/analyzed/detection/detection_maps.png)
## Validation status

- Monochromatic 100 keV, 2 cm water: `T_mc/T_analytic = 1.001` (μ, geometry,
  ray model consistent).
- Built-in phantom (36-view spectral scan): per-bin ratios ≈ 1.0–1.1 on
  well-statistics views; best views 0.98–1.05.
- CAD/GDML model (Al pipe + Fe insert, 24 views): 0.94–1.06 per bin on all
  views (strong bins). Residuals: coherent-scatter tagging, G4-vs-XCOM
  cross-section differences, MC noise — increase `n_primaries_per_view`.
- 20-ft container (MeV, `configs/container_quick.json`): 0.8–1.45 per bin.
  The MC is trustworthy (verified by material bisection: transparent-steel
  test); the residual is in the analytic GT: embedded MeV μ tables are
  approximate (±10-15%), and with L(walls) ≈ 3.4 a 10% μ error becomes a
  ~35% error in T. Improve by fetching exact NIST XCOM values (extend
  `_BUILTIN_MEV` in `tools/xcom.py`) or dumping μ from Geant4 itself.

## Tuning knobs (config JSON)

`bins_keV` (2–8 bins), `views.n`, `n_primaries_per_view`, `spectrum.*`,
`detector.*` (pixels, pitch, thickness, material, resolution, blur),
`source_spot_mm`, `exposure_s`, `detector_io.*` (PSF, motion blur, Poisson,
bias/read noise/dark rate), `ground_truth.*` (voxel size, grid, ray samples),
`threads`, `seed`. All are also available as `/xena/...` UI commands
(`/xena/print` dumps the current config; see `messenger.cc`).
