# Analyzer — stage-1 flat/dark correction on GPU (Vulkan)

`flat_dark_correction.jl` = XenaDat (XENADAT1 binary loader + CPU reference) +
XenaGPU (Vulkan 1.1 compute engine via [Vulkan.jl](https://github.com/JuliaGPU/Vulkan.jl)) + driver.

## What it computes

For **all views in one dispatch per kernel** (the operation is identical per
view — perfectly data-parallel):

1. **Flat/dark correction + Beer-Lambert:**
   `p[u,v,bin,view] = -log((I − dark + eps) / (I0 − s0 − dark + eps))`, clamped
2. **Scatter ground truth** from event tags: `s = sum(non-primary categories)`
   (validated: matches the Python packer exactly, 24394 = 24394 events)
3. **Photon-starvation mask** (`sum_bins(counts) < n_min`)
4. `p_ideal` (tagged primary, response-free) for validation

Outputs (numpy `.npy`, Fortran order, indexed `[u, v, bin, view]`):
`p.npy`, `s_truth.npy`, `starved.npy`, `p_ideal.npy`, `report.txt`.

## Run

```bash
cd Analyzer
julia --project=. -e 'using Pkg; Pkg.add("Vulkan")'   # once
./build_shaders.sh                                    # once (or use the .spv files)
julia --project=. flat_dark_correction.jl ../out_container_800m_prod
julia --project=. flat_dark_correction.jl <dat_dir> --out mydir --check
```

`--check` additionally runs the CPU reference and reports `max|p_gpu − p_cpu|`.

## GPU support matrix

| Platform | Status |
|---|---|
| **Jetson (Orin/Xavier, native NVIDIA Vulkan)** | Full GPU path — standard vkQueueSubmit on the native driver, no portability layers. Auto: no ICD env needed. |
| **Desktop Linux/Windows + Vulkan GPU** | Full GPU path. |
| **Apple Silicon + MoltenVK (dev Macs)** | The whole chain works (device, memory, buffers, pipelines — compute shaders translate), but `vkQueueSubmit` itself crashes the process on some macOS+MoltenVK combinations (reproduced with an *empty* shader: it is a driver/bindings-level fault, not shader- or app-level). The analyzer therefore probes the submit path in a **subprocess canary** first; if it fails it runs the threaded-CPU path automatically. Results are always produced. |

The canary (`shaders/xena_canary.spv` + `XenaGPU.canary_ok()`) exists because
driver crashes (SIGBUS) cannot be caught in-process. It costs ~5 s at startup.

## Files

- `flat_dark_correction.jl` — everything: XenaDat + XenaGPU + driver
- `shaders/*.comp` — GLSL compute sources; `shaders/*.spv` — compiled SPIR-V
  (Vulkan 1.0 target, runtime arrays + vec4-packed push constants — the
  most portable compute pattern)
- `build_shaders.sh` — recompile (glslangValidator or glslc; compiles in a
  temp ASCII path because SPIR-V tools choke on non-ASCII paths)

## Verified (M1 Max, production dataset `out_container_800m_prod`)

- 24 views, 320×340×4 bins: **p vs raw .dat files: max|Δ| = 1.9e-7 (Float32)**
- s_truth totals: exact match with the Python packer
- report: 2,442,099 counts, scatter fraction 0.999% (tagged truth), 95.7%
  starved pixels (<10 counts/view — the 20-ft steel container at 9 MeV is dark),
  CPU compute 2.5 s for all 24 views

## Stage 2 — spectral basis decomposition (`linear_integrals.jl`)

```bash
julia --project=. linear_integrals.jl ../out_container_800m_prod     # after stage 1
julia --project=. linear_integrals.jl <dir> --spectrum <file> --check --no-refine
```

Consumes stage-1 outputs (`analyzed/p.npy`, `starved.npy`) + the raw `.dat`
files (Poisson weights, bin edges, Eref, per-view exposure) + the spectrum
file (same one the simulator used). Model per ray:
`p_k = -log(Σ_m C[k,m] e^{-b1 f1(E) - b2 f2(E)})`, f1=(Eref/E)³
(photoelectric), f2=KN(E)/KN(Eref) (Compton); NNLS + grid init + projected
Gauss-Newton. **One GPU work item per ray** (`shaders/xena_basis.spv`);
the candidate grid is a shared precomputed table (spectrum is common to
all rays). CPU reference = the original solver, threaded over views.

Driver details:
- **exposure normalization**: stage-1 `p` uses the raw flat counts, so the
  driver subtracts `log(N_flat/N_view)` per view (from the dat headers) —
  required for ABSOLUTE basis coefficients.
- outputs in `analyzed/`: `B1.npy`, `B2.npy`, `p_eff.npy` [u,v,view],
  `residual.npy` [u,v,bin,view], `stage2_report.txt`.
- self-test on a synthetic ray (known truth) runs on every invocation;
  solver recovery is exact (err = 0.0).
- current production statistics: only ~4% of rays pass the ≥10-count
  threshold (per-pixel counts ~1–2 in a 20-ft steel container at 9 MeV).
  For per-ray decomposition, raise `n_primaries_per_view` (~50–100×) or
  aggregate pixels/bins first; the module itself is statistics-agnostic.

## Stage 3 — tomographic reconstruction (`reconstruction.jl`)

```bash
julia --project=. reconstruction.jl ../out_container_800m_prod     --solver mlem --iters 50 --slices 60:75        # after stage 2
# solvers: fbp | mlem | osem | fista | zernike
# options: --n N --voxel mm --lambda L --subset K --views n --basis p_eff|B1|B2
```

**Discretization**: slice-wise 2D parallel beam. Rotation axis = z, each
detector row v = one z-slice; magnification-corrected geometry from the
dat headers (ds = pitch/mag, view angle = −θ, gantry-equivalent).
Forward = ray-driven Joseph (bilinear voxel weights); backward =
pixel-driven linear interpolation (near-adjoint pair, mismatch ~5e-4).
**GPU**: `shaders/xena_fwd2d.comp` + `xena_bwd2d.comp` — one work item
per ray / per voxel, ALL slices in ONE dispatch, host-mapped buffers so
the solver glue runs on CPU with zero transfers; canary-gated CPU
fallback (threaded).

**Solvers** (all take the stage-2 `p_eff`/B1/B2 sinograms, starved rays
excluded, Poisson weights):
- **FBP** — Ram-Lak ramp (spatial-domain kernel, no FFT dependency)
- **MLEM** — multiplicative Poisson-ML update, ratio/physical caps for
  stability
- **OSEM** — interleaved view subsets
- **FISTA-TV** — ½||Ax−y||²_W + λ·TV_ε (Huber), FISTA with a
  power-iteration Lipschitz estimate
- **Zernike modal** — 15 low-order modes projected through the SAME
  projector, small weighted LSQ; coefficient covariance → the
  uncertainty map (the few-view solver: works from 3–10 views)
- uncertainty: MLEM variance image x/B(w); Zernike: cov propagation

**Phantom self-test** (runs on every invocation, active backend):
adjoint dot-test + all five solvers on a container-like phantom with
Poisson noise (10⁵ photons):

| solver | RMSE (phantom μ ~ 0.03/mm) |
|---|---|
| MLEM | **0.0016** |
| OSEM | 0.0016 |
| FISTA-TV | 0.0020 |
| Zernike (15 modes) | 0.0024 |
| FBP (24 views) | 0.0027 |

Outputs → `analyzed/recon/`: `mu_<basis>.npy` [N,N,S] (μ at E_ref,
1/mm), `uncertainty_<basis>.npy`, `slice_z_mm.npy`, `recon_report.txt`.

**Data caveat (production container set)**: only ~4% of rays pass the
stage-2 starved threshold overall, and in the object-region slices just
~0.3% (408 / 122,880 rays) — the reconstruction there is under-determined
(saturates at the physical μ cap). The FOV is also truncated (panel sees
±1.28 m of the 3.3 m rotation sweep). Raise `n_primaries_per_view` in the
scan config for object-region imaging; the reconstruction stack itself is
validated and statistics-agnostic.

## Stage 4 — non-imaging analysis (`nonimaging_analysis.jl`)

```bash
julia --project=. nonimaging_analysis.jl ../out_container_800m_prod     --materials Fe,C,O --bootstrap 8 [--slices a:b] [--region x0:y0:x1:y1]
```

Consumes stage-2 outputs (B1/B2 basis sinograms) and reconstructs the
basis maps through the stage-3 machinery (GPU projectors inherited), then:

1. **Per-voxel material decomposition**: XCOM dictionary μᵢ(E) (same tables
   as the ground truth) → basis coordinates (α₁ᵢ, α₂ᵢ) per material →
   **exact NNLS** (b₁,b₂) = Σνᵢ(α₁ᵢ,α₂ᵢ), ν ≥ 0 by pair enumeration
   (2 equations → support ≤ 2; GPU kernel `shaders/xena_matdec.comp`,
   one work item per voxel; identical CPU reference) → weight maps wᵢ
   (Σw=1), effective density ρ, effective Z (Mayneord, exponent 2.94).
2. **Geometric inference**: 2-phase Chan-Vese-lite segmentation of μ_eff,
   boundary extraction, RANSAC lines (walls) and circles (cylinders) in
   real-space mm → `primitives.txt` (CAD-like description).
3. **Hypothesis testing**: dense-insert region vs background —
   d' (separability), ROC/AUC (Mann-Whitney), p-value; between-view
   data-consistency from stage-2 residuals (anomalous view flags).
4. **UQ**: bootstrap over view subsets → reconstruction + decomposition →
   σ on the composition histogram (material → volume/mass ± σ).

Outputs → `analyzed/nonimaging/`: `w_<mat>.npy`, `rho_eff.npy`,
`zeff.npy`, `mu_eff.npy`, `segmentation.npy`, `composition.txt`,
`primitives.txt`, `report.txt`.

**Physics honesty (validated by the built-in self-tests)**:
- **MeV regime (this container dataset)**: photoelectric basis ≈ 0 → all
  materials collapse onto one Compton axis (α₁≈0, α₂ nearly identical) —
  per-voxel material separation is *physically impossible* at 0.8–9 MeV
  with 2 bases; the decomposition degenerates to an effective-density
  map. The kVp self-test (Fe vs Al, 30–150 keV) proves the CODE
  separates materials exactly when the physics allows (mixtures recovered
  to machine precision).
- The production data is also photon-starved in the object region
  (103 valid rays / 30720), so the maps are dominated by the μ cap and
  the segmentation/RANSAC operate on the saturated reconstruction.
