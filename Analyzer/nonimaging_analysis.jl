include(joinpath(@__DIR__, "reconstruction.jl"))

module NonImaging

using LinearAlgebra: dot
using Statistics: mean, std, var
import Random
import ..LinearIntegrals
using ..XenaGPU
export Material, material_dictionary, decompose_voxels, decompose_voxels_gpu,
       chanvese2, majority3!, boundary_points, ransac_lines, ransac_circles,
       hypothesis_test, auc_mannwhitney, normal_cdf, zeff_mayneord,
       fit_basis2, composition_histogram

const XCOM_E = [400., 500., 600., 800., 1000., 1250., 1500., 2000., 3000.,
                4000., 5000., 6000., 8000., 10000., 12000., 15000., 18000.,
                20000., 25000., 30000., 35000., 40000.]
const MU_TABLES = Dict(
    "Fe" => [0.0930, 0.0841, 0.0772, 0.0678, 0.0599, 0.0532, 0.0488, 0.0445,
             0.0404, 0.0378, 0.0363, 0.0353, 0.0340, 0.0318, 0.0328, 0.0342,
             0.0355, 0.0363, 0.0379, 0.0393, 0.0406, 0.0418],
    "Cu" => [0.0922, 0.0838, 0.0767, 0.0673, 0.0600, 0.0534, 0.0492, 0.0450,
             0.0413, 0.0394, 0.0382, 0.0373, 0.0361, 0.0342, 0.0355, 0.0373,
             0.0389, 0.0400, 0.0421, 0.0440, 0.0457, 0.0473],
    "C"  => [0.1015, 0.0920, 0.0837, 0.0713, 0.0637, 0.0568, 0.0518, 0.0445,
             0.0342, 0.0301, 0.0279, 0.0264, 0.0248, 0.0238, 0.0241, 0.0245,
             0.0249, 0.0252, 0.0258, 0.0263, 0.0268, 0.0272],
    "O"  => [0.1017, 0.0922, 0.0839, 0.0715, 0.0639, 0.0570, 0.0520, 0.0447,
             0.0344, 0.0303, 0.0281, 0.0266, 0.0250, 0.0240, 0.0243, 0.0247,
             0.0251, 0.0254, 0.0260, 0.0265, 0.0270, 0.0274],
    "Al" => [0.0996, 0.0903, 0.0821, 0.0700, 0.0614, 0.0547, 0.0499, 0.0429,
             0.0333, 0.0295, 0.0275, 0.0262, 0.0248, 0.0241, 0.0245, 0.0251,
             0.0256, 0.0260, 0.0268, 0.0275, 0.0281, 0.0287],
)
const XCOM_E_LO = [10., 15., 20., 30., 40., 50., 60., 80., 100., 150., 200.]
const MU_TABLES_LO = Dict(
    "Fe" => [170.6, 57.08, 25.68, 8.176, 3.629, 1.958, 1.205, 0.5952, 0.3717, 0.1964, 0.1460],
    "Al" => [26.23, 7.955, 3.441, 1.128, 0.5685, 0.3681, 0.2778, 0.2018, 0.1704, 0.1378, 0.1223],
)
const MAT_PROPS = Dict(
    "Fe" => (26, 55.85, 7.87),
    "Cu" => (29, 63.55, 8.96),
    "C"  => (6, 12.01, 0.65),
    "O"  => (8, 16.00, 0.001225),
    "Al" => (13, 26.98, 2.70),
)

struct Material
    name::String
    Z::Int; A::Float64; rho_nom::Float64
    alpha::NTuple{2, Float64}
end

function mu_at(name::String, E::Real)
    if E < 400.0 && haskey(MU_TABLES_LO, name)
        t = MU_TABLES_LO[name]
        return exp(log(t[1]) + (log(E) - log(XCOM_E_LO[1])) /
                   (log(XCOM_E_LO[end]) - log(XCOM_E_LO[1])) *
                   (log(t[end]) - log(t[1])))
    end
    tbl = MU_TABLES[name]
    return exp(log(tbl[1]) + (log(E) - log(XCOM_E[1])) /
               (log(XCOM_E[end]) - log(XCOM_E[1])) *
               (log(tbl[end]) - log(tbl[1])))
end

function fit_basis2(name::String, spec::LinearIntegrals.Spectrum, Eref::Real)
    f1 = LinearIntegrals.f_photo.(spec.E; Eref)
    f2 = LinearIntegrals.f_compton.(spec.E; Eref)
    mu = [mu_at(name, E) for E in spec.E]
    w = spec.density
    m11 = sum(w .* f1 .^ 2); m22 = sum(w .* f2 .^ 2); m12 = sum(w .* f1 .* f2)
    r1 = sum(w .* f1 .* mu); r2 = sum(w .* f2 .* mu)
    det = m11 * m22 - m12^2
    a1 = a2 = 0.0
    if abs(det) > 1e-30
        t1 = (m22 * r1 - m12 * r2) / det
        t2 = (m11 * r2 - m12 * r1) / det
        if t1 >= 0 && t2 >= 0
            a1, a2 = t1, t2
        elseif t1 >= 0
            a1 = r1 / max(m11, 1e-30)
        elseif t2 >= 0
            a2 = r2 / max(m22, 1e-30)
        end
    else
        a1 = r1 / max(m11, 1e-30)
    end
    rms = sqrt(sum(w .* (mu .- (a1 .* f1 .+ a2 .* f2)) .^ 2) / sum(w))
    Z, A, rho = MAT_PROPS[name]
    return Material(name, Z, A, rho, (0.1 * a1, 0.1 * a2)), rms
end

function material_dictionary(names::Vector{String}, spec, Eref::Real)
    mats = Material[]
    for n in names
        haskey(MU_TABLES, n) || error("unknown material '$n' (have: $(collect(keys(MU_TABLES))))")
        m, rms = fit_basis2(n, spec, Eref)
        println("  material $(rpad(n, 4)) alpha=($(round(m.alpha[1]; digits=5)), $(round(m.alpha[2]; digits=5))) 1/mm/(g/cm^3)  fit_rms=$(round(rms; digits=5)) cm^2/g  (alpha1+alpha2 ~ mu/rho(Eref)=$(round(mu_at(n, Eref); digits=4)))")
        push!(mats, m)
    end
    return mats
end

function decompose_voxels(b12::Vector{Float32}, mats::Vector{Material})
    K = length(mats)
    nvox = length(b12) ÷ 2
    A = zeros(Float64, K, 2)
    Z = zeros(K); Afrac = zeros(K)
    for (m, mat) in enumerate(mats)
        A[m, 1] = mat.alpha[1]; A[m, 2] = mat.alpha[2]
        Z[m] = mat.Z; Afrac[m] = mat.A
    end
    W = zeros(Float32, nvox, K)
    rho = zeros(Float32, nvox)
    zeff = zeros(Float32, nvox)
    Threads.@threads for i in 1:nvox
        b1 = Float64(b12[2i - 1]); b2 = Float64(b12[2i])
        best = zeros(K); bestr = b1^2 + b2^2
        for m in 1:K
            nn = A[m, 1]^2 + A[m, 2]^2
            nn < 1e-30 && continue
            t = (b1 * A[m, 1] + b2 * A[m, 2]) / nn
            t < 0 && continue
            r = (b1 - t * A[m, 1])^2 + (b2 - t * A[m, 2])^2
            if r < bestr
                bestr = r; fill!(best, 0.0); best[m] = t
            end
        end
        for m in 1:K, l in (m + 1):K
            det = A[m, 1] * A[l, 2] - A[l, 1] * A[m, 2]
            abs(det) < 1e-30 && continue
            tm = (b1 * A[l, 2] - b2 * A[l, 1]) / det
            tl = (b2 * A[m, 1] - b1 * A[m, 2]) / det
            (tm < 0 || tl < 0) && continue
            r = (b1 - tm * A[m, 1] - tl * A[l, 1])^2 +
                (b2 - tm * A[m, 2] - tl * A[l, 2])^2
            if r < bestr
                bestr = r; fill!(best, 0.0); best[m] = tm; best[l] = tl
            end
        end
        rhot = sum(best)
        for m in 1:K
            W[i, m] = rhot > 1e-12 ? best[m] / rhot : 0.0f0
        end
        rho[i] = rhot
        zeff[i] = zeff_mayneord(vec(W[i, :]), Z, Afrac)
    end
    return W, rho, zeff
end

function decompose_voxels_gpu(b12::Vector{Float32}, mats::Vector{Material})
    K = length(mats)
    nvox = length(b12) ÷ 2
    K <= 4 || error("GPU kernel supports K <= 4 materials")
    ctx = XenaGPU.VkCtx()
    k = XenaGPU.Kernel(ctx, joinpath(@__DIR__, "shaders", "xena_matdec.spv"), 6, 16)
    bB = XenaGPU.GpuBuf(ctx, 4 * length(b12)); XenaGPU.upload!(bB, b12)
    Am = Float32.(vec(vcat([(m.alpha[1], m.alpha[2])' for m in mats]...)))[1:2K]
    bA = XenaGPU.GpuBuf(ctx, 4 * 2K); XenaGPU.upload!(bA, Am)
    ZA = Float32.(vec(vcat([(m.Z, m.A)' for m in mats]...)))[1:2K]
    bZ = XenaGPU.GpuBuf(ctx, 4 * 2K); XenaGPU.upload!(bZ, ZA)
    bW = XenaGPU.GpuBuf(ctx, 4 * nvox * K)
    bR = XenaGPU.GpuBuf(ctx, 4 * nvox)
    bZeff = XenaGPU.GpuBuf(ctx, 4 * nvox)
    XenaGPU.bind!(ctx, k, [bB, bA, bZ, bW, bR, bZeff])
    pc = UInt32[nvox, K, 0, 0]
    XenaGPU.dispatch!(ctx, k, nvox, Vector{UInt8}(reinterpret(UInt8, pc)))
    W = copy(unsafe_wrap(Vector{Float32}, Ptr{Float32}(bW.ptr), nvox * K))
    rho = copy(unsafe_wrap(Vector{Float32}, Ptr{Float32}(bR.ptr), nvox))
    zeff = copy(unsafe_wrap(Vector{Float32}, Ptr{Float32}(bZeff.ptr), nvox))
    return reshape(W, K, nvox)', rho, zeff, ctx.device_name
end

function zeff_mayneord(w::Vector{Float32}, Z::Vector, A::Vector)
    fe = 0.0; zs = 0.0
    for m in eachindex(w)
        f = w[m] * Z[m] / A[m]
        fe += f
        zs += f * Z[m]^2.94
    end
    return (fe > 1e-12 && zs > 0) ? (zs / fe)^(1 / 2.94) : 0.0f0
end

function chanvese2(img::AbstractMatrix{<:Real}; iters::Int=15)
    m, n = size(img)
    mask = img .> (sum(img) / length(img))
    for _ in 1:iters
        c1 = mean(img[mask]); c2 = mean(img[.!mask])
        (isfinite(c1) && isfinite(c2)) || break
        mask .= abs.(img .- c1) .< abs.(img .- c2)
        majority3!(mask)
    end
    return mask
end

function majority3!(mask::AbstractMatrix{Bool})
    m, n = size(mask)
    c = copy(mask)
    for j in 2:(n - 1), i in 2:(m - 1)
        s = sum(c[i - 1:i + 1, j - 1:j + 1])
        mask[i, j] = s >= 5
    end
    return mask
end

function boundary_points(mask::AbstractMatrix{Bool}, delta::Real)
    m, n = size(mask)
    pts = Vector{Tuple{Float64, Float64}}()
    half = 0.5 * (n - 1)
    for b in 2:(n - 1), a in 2:(m - 1)
        mask[a, b] || continue
        if !mask[a - 1, b] || !mask[a + 1, b] || !mask[a, b - 1] || !mask[a, b + 1]
            push!(pts, ((a - half) * delta, (b - half) * delta))
        end
    end
    return pts
end

function ransac_lines(pts::Vector{Tuple{Float64,Float64}}; max_lines::Int=4,
                      tol::Real=30.0, min_inliers::Int=50, rng=nothing,
                      iters::Int=2000)
    lines = []
    remaining = copy(pts)
    rng = rng === nothing ? Random.MersenneTwister(11) : rng
    for _ in 1:max_lines
        best = nothing; bestn = 0
        isempty(remaining) && break
        for _ in 1:iters
            length(remaining) < 2 && break
            i, j = rand(rng, 1:length(remaining), 2)
            i == j && continue
            p, q = remaining[i], remaining[j]
            d = (q[1] - p[1], q[2] - p[2])
            nd = hypot(d...)
            nd < 1e-9 && continue
            n = 0
            for r in remaining
                dist = abs((r[1] - p[1]) * d[2] - (r[2] - p[2]) * d[1]) / nd
                dist <= tol && (n += 1)
            end
            if n > bestn
                bestn = n; best = (p, (d[1] / nd, d[2] / nd))
            end
        end
        best === nothing && break
        bestn >= min_inliers || break
        p, dirv = best
        inl = filter(r -> abs((r[1] - p[1]) * dirv[2] - (r[2] - p[2]) * dirv[1]) <= tol, remaining)
        push!(lines, (p, dirv, inl, bestn))
        remaining = setdiff(remaining, inl)
    end
    return lines
end

function ransac_circles(pts::Vector{Tuple{Float64,Float64}}; max_circles::Int=2,
                        tol::Real=30.0, min_inliers::Int=80, rng=nothing,
                        iters::Int=2000)
    circles = []
    remaining = copy(pts)
    rng = rng === nothing ? Random.MersenneTwister(13) : rng
    for _ in 1:max_circles
        best = nothing; bestn = 0
        isempty(remaining) && break
        for _ in 1:iters
            length(remaining) < 3 && break
            idx = rand(rng, 1:length(remaining), 3)
            length(unique(idx)) < 3 && continue
            p, q, r = remaining[idx[1]], remaining[idx[2]], remaining[idx[3]]
            ax, ay = p; bx, by = q; cx, cy = r
            d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
            abs(d) < 1e-9 && continue
            ux = ((ax^2 + ay^2) * (by - cy) + (bx^2 + by^2) * (cy - ay) +
                  (cx^2 + cy^2) * (ay - by)) / d
            uy = ((ax^2 + ay^2) * (cx - bx) + (bx^2 + by^2) * (ax - cx) +
                  (cx^2 + cy^2) * (bx - ax)) / d
            R = hypot(ax - ux, ay - uy)
            (1e-3 < R < 1e6) || continue
            n = 0
            for t in remaining
                abs(hypot(t[1] - ux, t[2] - uy) - R) <= tol && (n += 1)
            end
            if n > bestn
                bestn = n; best = ((ux, uy), R)
            end
        end
        best === nothing && break
        bestn >= min_inliers || break
        cen, R = best
        inl = filter(t -> abs(hypot(t[1] - cen[1], t[2] - cen[2]) - R) <= tol, remaining)
        push!(circles, (cen, R, inl, bestn))
        remaining = setdiff(remaining, inl)
    end
    return circles
end

function normal_cdf(x::Real)
    t = 1 / (1 + 0.2316419 * abs(x))
    d = 0.3989422804014327 * exp(-x^2 / 2)
    p = d * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 +
         t * (-1.821255978 + t * 1.330274429))))
    return x >= 0 ? 1 - p : p
end

function auc_mannwhitney(a::Vector{<:Real}, b::Vector{<:Real})
    (isempty(a) || isempty(b)) && return NaN
    allv = vcat(a, b)
    ranks = similar(allv, Float64)
    sorted = sortperm(allv)
    i = 1
    while i <= length(allv)
        j = i
        while j < length(allv) && allv[sorted[j + 1]] == allv[sorted[i]]
            j += 1
        end
        r = (i + j) / 2
        for k in i:j
            ranks[sorted[k]] = r
        end
        i = j + 1
    end
    na = length(a)
    ra = sum(ranks[1:na])
    return (ra - na * (na + 1) / 2) / (na * length(b))
end

function hypothesis_test(mu::AbstractMatrix{<:Real}, regionX::AbstractMatrix{Bool},
                         regionBG::AbstractMatrix{Bool})
    a = Float64.(mu[regionX]); b = Float64.(mu[regionBG])
    (isempty(a) || isempty(b)) && return (dprime=NaN, auc=NaN, p=NaN, nX=0, nBG=0)
    mx = mean(a); mb = mean(b)
    vx = var(a); vb = var(b)
    dp = (mx - mb) / sqrt(vx + vb + 1e-30)
    auc = auc_mannwhitney(a, b)
    p = 1 - normal_cdf(dp)
    return (dprime = dp, auc = auc, p = p, nX = length(a), nBG = length(b),
            meanX = mx, meanBG = mb)
end

function composition_histogram(W::AbstractMatrix{Float32},
                               mats::Vector{Material}, dv::Float64)
    K = length(mats)
    out = []
    nvox = size(W, 1)
    for m in 1:K
        vol = sum(W[:, m]) * dv
        mass = sum(W[:, m]) * dv * mats[m].rho_nom
        push!(out, (name = mats[m].name, volume_mm3 = vol, mass_g = mass,
                    frac_mean = sum(W[:, m]) / max(nvox, 1)))
    end
    return out
end

end

using Statistics: mean, std
using .NonImaging
using .XenaRecon
using .XenaDat
using .XenaGPU
using .LinearIntegrals

function main(args::Vector{String})
    dat_dir = "../out_container_800m_prod"
    iters = 40; N = 256; voxel = 0.0; slices = ""
    materials = ["Fe", "C", "O"]
    bootstrap = 8; region = ""
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--iters" && i < length(args); iters = parse(Int, args[i+1]); i += 1
        elseif a == "--n" && i < length(args); N = parse(Int, args[i+1]); i += 1
        elseif a == "--voxel" && i < length(args); voxel = parse(Float64, args[i+1]); i += 1
        elseif a == "--slices" && i < length(args); slices = args[i+1]; i += 1
        elseif a == "--materials" && i < length(args); materials = split(args[i+1], ","); i += 1
        elseif a == "--bootstrap" && i < length(args); bootstrap = parse(Int, args[i+1]); i += 1
        elseif a == "--region" && i < length(args); region = args[i+1]; i += 1
        elseif !startswith(a, "--"); dat_dir = a
        end
        i += 1
    end
    println("== XENA stage-4: non-imaging analysis ==")
    println("dat dir: ", dat_dir)

    analyzed = joinpath(dat_dir, "analyzed")
    isfile(joinpath(analyzed, "B1.npy")) ||
        error("run linear_integrals.jl (stage 2) first")
    B1 = load_npy(joinpath(analyzed, "B1.npy"))
    B2 = load_npy(joinpath(analyzed, "B2.npy"))
    starved = load_npy(joinpath(analyzed, "starved.npy"))
    flatf = XenaDat.load_dat(joinpath(dat_dir, "flat.dat"))
    files = sort(filter(x -> occursin(r"^view_\d+\.dat$", basename(x)),
                        readdir(dat_dir; join=true)))
    frames = Vector{XenaDat.XenaFrame}(undef, length(files))
    Threads.@threads for j in eachindex(files)
        frames[j] = XenaDat.load_dat(files[j])
    end
    order = sortperm([Int(f.hdr.view_idx) for f in frames]); frames = frames[order]
    V = length(frames); nu, nv = Int(flatf.hdr.nu), Int(flatf.hdr.nv)
    counts = cat([f.counts_total for f in frames]...; dims = 4)

    mag = flatf.hdr.sdd_mm / flatf.hdr.sod_mm
    ds = flatf.hdr.pitch_mm / mag
    angles = [-deg2rad(Float64(f.hdr.theta_deg)) for f in frames]
    U = nu
    voxel <= 0 && (voxel = 2 * 3300.0 / N)
    if isempty(slices)
        slice_list = [70, 72, 74, 76]
    else
        a, b = parse.(Int, split(slices, ":"))
        slice_list = collect(a:b)
    end
    S = length(slice_list)
    g = XenaRecon.ReconGeom(N, U, V, S, voxel, ds, angles)
    println("grid: $N x $N @ $(round(voxel; digits=1)) mm, slices: ", slice_list)

    spec = LinearIntegrals.load_spectrum(joinpath(dirname(abspath(dat_dir)),
                                                  "configs", "spectrum_meV.txt"))
    Eref = Float64(flatf.hdr.eref_kev)
    println("material dictionary (basis fit, Eref = $Eref keV):")
    mats = NonImaging.material_dictionary(String.(materials), spec, Eref)

    println("---- self-test: dictionary round-trip ----")
    for (nm, nuv) in [("pure wood", [0.65, 0.0, 0.0]),
                      ("steel 30% / wood 70%", [0.3 * 7.87, 0.7 * 0.65, 0.0]),
                      ("air", [0.0, 0.0, 0.001225])]
        b = Float32[sum(nuv[m] * mats[m].alpha[1] for m in 1:3),
                    sum(nuv[m] * mats[m].alpha[2] for m in 1:3)]
        W, rho, zeff = NonImaging.decompose_voxels(b, mats)
        println(rpad(nm, 24), " -> rho=", round(rho[1]; digits=4),
                "  w = ", round.(W[1, :]; digits=3),
                "  Zeff = ", round(zeff[1]; digits=2))
    end
    println("---- self-test: kVp dictionary (Fe vs Al, 30-150 keV) ----")
    Ek = collect(30.0:5.0:150.0)
    Sk = Ek .^ -1.5
    spec_k = LinearIntegrals.Spectrum(Ek, Sk)
    mats_k = NonImaging.material_dictionary(["Fe", "Al"], spec_k, 60.0)
    for (nm, nuv) in [("pure Fe", [7.87, 0.0]), ("pure Al", [0.0, 2.70]),
                      ("Fe 10% / Al 90%", [0.787, 2.43])]
        b = Float32[sum(nuv[m] * mats_k[m].alpha[1] for m in 1:2),
                    sum(nuv[m] * mats_k[m].alpha[2] for m in 1:2)]
        W, rho, zeff = NonImaging.decompose_voxels(b, mats_k)
        println(rpad(nm, 20), " -> rho=", round(rho[1]; digits=3),
                "  w = ", round.(W[1, :]; digits=3),
                "  Zeff = ", round(zeff[1]; digits=2))
    end
    println("---- self-test done ----")

    XenaGPU.init_vulkan_env!()
    okc, whyc = XenaGPU.canary_ok()
    println("GPU: ", okc ? "available" : "unavailable ($whyc) — CPU projectors")
    gpu = nothing

    function recon_basis(B::Array{Float32,3}, name::String)
        yval = zeros(Float32, V * U * S); ymask = zeros(Float32, V * U * S)
        wgt = zeros(Float32, V * U * S)
        for (si, v) in enumerate(slice_list), iv in 1:V, iu in 1:U
            idx = (si - 1) + S * ((iu - 1) + U * (iv - 1)) + 1
            if !starved[iu, v, iv]
                pv = B[iu, v, iv]
                isfinite(pv) && (yval[idx] = pv; ymask[idx] = 1.0f0)
            end
            wgt[idx] = sum(Int, counts[iu, v, :, iv])
        end
        x = fill(0.02f0, N * N * S)
        XenaRecon.mlem!(x, yval, ymask, g; iters = iters, gpu = nothing)
        println("reconstructed $name: valid rays ", Int(sum(ymask)),
                " / ", length(ymask), "  range [",
                round(minimum(x); digits = 4), ", ", round(maximum(x); digits = 4), "]")
        return x
    end
    b1 = recon_basis(B1, "B1")
    b2 = recon_basis(B2, "B2")
    b12 = Vector{Float32}(undef, 2 * N * N * S)
    b12[1:2:end] .= b1; b12[2:2:end] .= b2

    W, rho, zeff = if okc
        try
            Wg, rg, zg, dev = NonImaging.decompose_voxels_gpu(b12, mats)
            println("decomposition on GPU: ", dev)
            (Wg, rg, zg)
        catch e
            @warn "GPU decomposition failed — CPU" exception = e
            NonImaging.decompose_voxels(b12, mats)
        end
    else
        NonImaging.decompose_voxels(b12, mats)
    end

    out = joinpath(analyzed, "nonimaging")
    mkpath(out)
    mu = reshape(b1 .+ b2, N, N, S)
    XenaDat.save_npy(joinpath(out, "mu_eff.npy"), mu)
    XenaDat.save_npy(joinpath(out, "rho_eff.npy"), reshape(rho, N, N, S))
    XenaDat.save_npy(joinpath(out, "zeff.npy"), reshape(zeff, N, N, S))
    for m in eachindex(mats)
        XenaDat.save_npy(joinpath(out, "w_$(mats[m].name).npy"),
                         reshape(W[:, m], N, N, S))
    end

    dv = voxel^3
    hist = NonImaging.composition_histogram(W, mats, dv)
    hists = [hist]
    if bootstrap > 0
        println("bootstrap (view resampling, B=$bootstrap)...")
        rng = Random.MersenneTwister(21)
        for bi in 1:bootstrap
            vs = sort(randperm(rng, V)[1:max(2, min(V - 1, V * 2 ÷ 3))])
            gv = XenaRecon.ReconGeom(N, U, length(vs), S, voxel, ds, angles[vs])
            function recon_sub(B)
                yv = zeros(Float32, length(vs) * U * S)
                ym = zeros(Float32, length(yv))
                for (si, v) in enumerate(slice_list), (k, iv) in enumerate(vs), iu in 1:U
                    idx = (si - 1) + S * ((iu - 1) + U * (k - 1)) + 1
                    if !starved[iu, v, iv]
                        pv = B[iu, v, iv]
                        isfinite(pv) && (yv[idx] = pv; ym[idx] = 1.0f0)
                    end
                end
                x = fill(0.02f0, N * N * S)
                XenaRecon.mlem!(x, yv, ym, gv; iters = iters ÷ 2, gpu = nothing)
                return x
            end
            bb = Vector{Float32}(undef, 2 * N * N * S)
            bb[1:2:end] .= recon_sub(B1)
            bb[2:2:end] .= recon_sub(B2)
            Wb, _, _ = NonImaging.decompose_voxels(bb, mats)
            push!(hists, NonImaging.composition_histogram(Wb, mats, dv))
        end
    end
    println("---- composition histogram (volume, mass; ± σ from view bootstrap) ----")
    open(joinpath(out, "composition.txt"), "w") do io
        println(io, "XENA stage-4: composition histogram (B=$bootstrap view bootstraps)")
        for (m, h) in enumerate(hist)
            vols = [hs[m].volume_mm3 for hs in hists]
            masses = [hs[m].mass_g for hs in hists]
            sv = length(vols) > 1 ? std(vols) : 0.0
            sm = length(masses) > 1 ? std(masses) : 0.0
            line = ("$(rpad(h.name, 4))  volume = $(round(h.volume_mm3 / 1e6; digits=3)) ± $(round(sv / 1e6; digits=3)) L" *
                    "   mass = $(round(h.mass_g / 1e3; digits=3)) ± $(round(sm / 1e3; digits=3)) kg" *
                    "   <w> = $(round(h.frac_mean; digits=3))")
            println(line)
            println(io, line)
        end
    end

    sl = mu[:, :, max(S ÷ 2, 1)]
    mask = NonImaging.chanvese2(sl; iters = 12)
    XenaDat.save_npy(joinpath(out, "segmentation.npy"), mask)
    pts = NonImaging.boundary_points(mask, voxel)
    println("segmentation: foreground ", count(mask), "/", length(mask),
            " px, boundary points: ", length(pts))
    lines = NonImaging.ransac_lines(pts; tol = 3voxel, min_inliers = 30)
    circles = NonImaging.ransac_circles(pts; tol = 3voxel, min_inliers = 40)
    open(joinpath(out, "primitives.txt"), "w") do io
        println(io, "RANSAC primitives (world mm, object frame, central slice z=",
                round((slice_list[max(S ÷ 2, 1)] - (nv - 1) / 2) * flatf.hdr.pitch_mm / mag; digits = 1), ")")
        for (k, (p, d, inl, n)) in enumerate(lines)
            ang = round(rad2deg(atan(d[2], d[1])); digits = 1)
            nx, ny = -d[2], d[1]
            c = nx * p[1] + ny * p[2]
            s = "line $k: through ($(round(p[1])), $(round(p[2]))), dir $(ang) deg, |c|=$(round(abs(c); digits=1)) mm, inliers=$n"
            println(io, s); println(s)
        end
        for (k, (cen, R, inl, n)) in enumerate(circles)
            s = "circle $k: center ($(round(cen[1])), $(round(cen[2]))), R=$(round(R; digits=1)) mm, inliers=$n"
            println(io, s); println(s)
        end
    end

    test = if isempty(region)
        hi = sl .> (maximum(sl) * 0.5)
        bg = .!mask .&& .!hi
        NonImaging.hypothesis_test(sl, hi, bg)
    else
        x0, y0, x1, y1 = parse.(Float64, split(region, ":"))
        half = 0.5 * (N - 1)
        reg = falses(N, N)
        for b in 1:N, a in 1:N
            vx = (a - half) * voxel; vy = (b - half) * voxel
            reg[a, b] = x0 <= vx <= x1 && y0 <= vy <= y1
        end
        NonImaging.hypothesis_test(sl, reg, .!reg)
    end
    println("hypothesis test (dense insert): d' = ", round(test.dprime; digits = 3),
            "  AUC = ", round(test.auc; digits = 4),
            "  p = ", round(test.p; digits = 6),
            "  (nX=$(test.nX), nBG=$(test.nBG))")

    respath = joinpath(analyzed, "residual.npy")
    if isfile(respath)
        res = load_npy(respath)
        per = [mean(abs.(res[:, :, :, iv][isfinite.(res[:, :, :, iv])])) for iv in 1:V]
        mu_ = mean(per); sd = std(per)
        zsc = (per .- mu_) ./ max(sd, 1e-9)
        bad = findall(z -> abs(z) > 2, zsc)
        println("view consistency: |res| mean per view = ", round(mu_; digits = 4),
                " ± ", round(sd; digits = 4), "; anomalous views (|z|>2): ",
                isempty(bad) ? "none" : string(bad))
    end

    open(joinpath(out, "report.txt"), "w") do io
        println(io, "XENA stage-4: non-imaging analysis report")
        println(io, "dat_dir: ", dat_dir)
        println(io, "materials: ", String.(materials), "  Eref: ", Eref, " keV")
        println(io, "grid: $N x $N x $S @ $(round(voxel; digits=2)) mm")
        println(io, "hypothesis: d'=", round(test.dprime; digits = 3),
                " AUC=", round(test.auc; digits = 4), " p=", round(test.p; digits=6))
        println(io, "mu_eff range: [", round(minimum(mu); digits = 5), ", ",
                round(maximum(mu); digits = 5), "]")
        println(io, "rho_eff range: [", round(minimum(rho); digits = 5), ", ",
                round(maximum(rho); digits = 5), "]")
        println(io, "Zeff range: [", round(minimum(zeff); digits = 2), ", ",
                round(maximum(zeff); digits = 2), "]")
    end
    det_path = joinpath(analyzed, "detection", "detection_report.txt")
    if isfile(det_path)
        println("\n---- detection summary (from detection.jl) ----")
        for line in eachline(det_path)
            println("  ", line)
        end
    end

    println("outputs -> ", out)
    return nothing
end

using Random: randperm, MersenneTwister
using Statistics: std
if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
