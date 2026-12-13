include(joinpath(@__DIR__, "reconstruction.jl"))

module XenaVol

using LinearAlgebra: dot
import ..XenaRecon, ..XenaDat, ..XenaGPU, ..LinearIntegrals

export load_npy_any, interp_loglog, gt_basis_alpha, classify_voxels,
       classify_voxels_1d, sample_gt, pearson, rmse_masked, broadband_p

function _parse_npy_header(io)
    magic = read(io, 6)
    magic == UInt8[0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59] || error("not an .npy file")
    skip(io, 2)
    hlen = read(io, UInt16)
    hdr = String(read(io, Int(hlen)))
    m = match(r"'descr'\s*:\s*'([^']*)'", hdr)
    m === nothing && error("no descr in npy header")
    dt = m.captures[1]
    T = dt == "<f4" ? Float32 : dt == "<f8" ? Float64 : dt == "|b1" ? Bool :
        dt == "|u1" ? UInt8 : dt == "<u4" ? UInt32 : dt == "<i4" ? Int32 :
        dt == "<u8" ? UInt64 : dt == "<i8" ? Int64 :
        error("unsupported dtype '$dt'")
    m = match(r"'fortran_order'\s*:\s*(\w+)", hdr)
    fortran = m === nothing ? false : m.captures[1] == "True"
    m = match(r"'shape'\s*:\s*\(([^)]*)\)", hdr)
    shape = m === nothing ? () :
            tuple([parse(Int, x) for x in split(m.captures[1], ",")
                   if !isempty(strip(x))]...)
    return T, shape, fortran
end

function load_npy_any(path::AbstractString)
    open(path, "r") do io
        T, shape, fortran = _parse_npy_header(io)
        raw = Vector{T}(undef, prod(shape))
        read!(io, raw)
        nd = length(shape)
        nd == 0 && return raw[1]
        if fortran || nd == 1
            return reshape(raw, shape)
        end
        return permutedims(reshape(raw, reverse(shape)),
                           ntuple(i -> nd - i + 1, nd))
    end
end

function interp_loglog(E::Real, Es::AbstractVector, Vs::AbstractVector)
    n = length(Es)
    n == 1 && return Vs[1]
    x = log(max(E, 1e-12))
    x <= log(Es[1]) && return Vs[1]
    x >= log(Es[n]) && return Vs[n]
    k = 1
    while k < n - 1 && log(Es[k + 1]) < x
        k += 1
    end
    t = (x - log(Es[k])) / (log(Es[k + 1]) - log(Es[k]))
    return Vs[k] * (1 - t) + Vs[k + 1] * t
end

function gt_basis_alpha(spec::LinearIntegrals.Spectrum, Eref::Real,
                        gtE::Vector{Float64}, gtMu::Matrix{Float64})
    f1 = [LinearIntegrals.f_photo(E; Eref) for E in spec.E]
    f2 = [LinearIntegrals.f_compton(E; Eref) for E in spec.E]
    w = spec.density
    nmat = size(gtMu, 1) - 1
    alpha = zeros(2, nmat)
    fit_rms = zeros(nmat)
    for m in 1:nmat
        mu = [interp_loglog(E, gtE, gtMu[m + 1, :]) for E in spec.E]
        m11 = sum(w .* f1 .^ 2); m22 = sum(w .* f2 .^ 2)
        m12 = sum(w .* f1 .* f2)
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
            else
                a2 = r2 / max(m22, 1e-30)
            end
        else
            a2 = r2 / max(m22, 1e-30)
        end
        alpha[1, m] = a1
        alpha[2, m] = a2
        pred = a1 .* f1 .+ a2 .* f2
        fit_rms[m] = sqrt(sum(w .* (pred .- mu) .^ 2) / max(sum(w), 1e-30))
    end
    return alpha, fit_rms
end

function broadband_p(counts::Array{UInt32,4}, flat::Array{UInt32,3},
                     nview::Vector{Float64}, nflat::Float64; h::Float64=0.5)
    nu, nv, nb, V = size(counts)
    p = zeros(Float64, nu, nv, V)
    wsum = zeros(Float64, nu, nv, V)
    for v in 1:V
        sc = nview[v] / nflat
        @inbounds for j in 1:nv, i in 1:nu
            c = 0.0
            f = 0.0
            for b in 1:nb
                c += Float64(counts[i, j, b, v])
                f += Float64(flat[i, j, b]) * sc
            end
            p[i, j, v] = -log((c + h) / (f + h))
            wsum[i, j, v] = c + h
        end
    end
    return p, wsum
end

function classify_voxels(B1::Array{Float32,3}, B2::Array{Float32,3},
                         alpha::Matrix{Float64}, rho_nom::Vector{Float64};
                         min_rho::Float64=1e-3)
    nmat = size(alpha, 2)
    pts = [0.1 * rho_nom[m] .* alpha[:, m] for m in 1:nmat]
    mat = zeros(Int32, size(B1))
    rho = zeros(Float32, size(B1))
    resid = zeros(Float32, size(B1))
    Threads.@threads for idx in eachindex(B1)
        b1 = Float64(B1[idx])
        b2 = Float64(B2[idx])
        bestm = 0
        bestr = b1 * b1 + b2 * b2
        for m in 1:nmat
            d1 = b1 - pts[m][1]
            d2 = b2 - pts[m][2]
            r = d1 * d1 + d2 * d2
            if r < bestr
                bestr = r
                bestm = m
            end
        end
        nrm = bestm > 0 ? alpha[1, bestm]^2 + alpha[2, bestm]^2 : 0.0
        s = nrm > 0 ? max((b1 * alpha[1, bestm] + b2 * alpha[2, bestm]) / nrm, 0.0) : 0.0
        rho_est = 10.0 * s
        if bestm > 0 && rho_est < min_rho
            bestm = 0
            rho_est = 0.0
        end
        mat[idx] = bestm
        rho[idx] = Float32(rho_est)
        resid[idx] = Float32(bestr)
    end
    return mat, rho, resid
end

function classify_voxels_1d(B::Array{Float32,3}, vpts::Vector{Float64},
                            rho_nom::Vector{Float64}; min_rho::Float64=1e-3)
    nmat = length(vpts)
    mat = zeros(Int32, size(B))
    rho = zeros(Float32, size(B))
    resid = zeros(Float32, size(B))
    Threads.@threads for idx in eachindex(B)
        b = Float64(B[idx])
        bestm = 0
        bestr = b * b
        for m in 1:nmat
            d = b - vpts[m]
            r = d * d
            if r < bestr
                bestr = r
                bestm = m
            end
        end
        rho_est = bestm > 0 ? rho_nom[bestm] * b / vpts[bestm] : 0.0
        if bestm > 0 && rho_est < min_rho
            bestm = 0
            rho_est = 0.0
        end
        mat[idx] = bestm
        rho[idx] = Float32(rho_est)
        resid[idx] = Float32(bestr)
    end
    return mat, rho, resid
end

function sample_gt(rho_gt::Array{Float32,3}, mat_gt::Array{UInt8,3}, vox::Float64,
                   gx::Vector{Float64}, gy::Vector{Float64}, gz::Vector{Float64})
    nx, ny, nz = size(rho_gt)
    rho = zeros(Float32, length(gx), length(gy), length(gz))
    m = zeros(UInt8, size(rho))
    for (r, z) in enumerate(gz), (b, y) in enumerate(gy), (a, x) in enumerate(gx)
        i = clamp(round(Int, x / vox + nx / 2 - 0.5), 0, nx - 1) + 1
        j = clamp(round(Int, y / vox + ny / 2 - 0.5), 0, ny - 1) + 1
        k = clamp(round(Int, z / vox + nz / 2 - 0.5), 0, nz - 1) + 1
        rho[a, b, r] = rho_gt[i, j, k]
        m[a, b, r] = mat_gt[i, j, k]
    end
    return rho, m
end

function pearson(x::AbstractArray, y::AbstractArray, mask::AbstractArray{Bool})
    sx = sy = sxx = syy = sxy = 0.0
    n = 0
    for i in eachindex(x)
        mask[i] || continue
        xv = Float64(x[i])
        yv = Float64(y[i])
        sx += xv; sy += yv
        sxx += xv * xv; syy += yv * yv
        sxy += xv * yv
        n += 1
    end
    n == 0 && return NaN
    cov = sxy - sx * sy / n
    vx = sxx - sx * sx / n
    vy = syy - sy * sy / n
    denom = sqrt(max(vx * vy, 0.0))
    denom > 0 || return NaN
    return cov / denom
end

function rmse_masked(x::AbstractArray, y::AbstractArray, mask::AbstractArray{Bool})
    s = 0.0
    n = 0
    for i in eachindex(x)
        mask[i] || continue
        d = Float64(x[i]) - Float64(y[i])
        s += d * d
        n += 1
    end
    n == 0 && return NaN
    return sqrt(s / n)
end

end

using .XenaVol
using .XenaRecon
using .XenaDat
using .XenaGPU
using LinearAlgebra: dot

function tosem!(x::Vector{Float32}, cvec::Vector{Float32}, i0vec::Vector{Float32},
                g::XenaRecon.ReconGeom; iters::Int=20, nsub::Int=6, gpu=nothing,
                eta::Float32=1f0, eps::Float32=1f-6, xmax::Float32=1f0)
    V = g.V
    delta = Float32(g.delta)
    nsub = min(nsub, V)
    subs = [UInt32.([(iv - 1) % nsub == k - 1 for iv in 1:V]) for k in 1:nsub]
    m = similar(cvec)
    d = similar(cvec)
    gvec = similar(x)
    svec = [similar(x) for _ in 1:nsub]
    for k in 1:nsub
        XenaRecon.bwd2d!(svec[k], i0vec, g, subs[k]; gpu = gpu)
        svec[k] .= delta .* max.(svec[k], eps)
    end
    for _ in 1:iters, k in 1:nsub
        XenaRecon.fwd2d!(m, x, g, subs[k]; gpu = gpu)
        @inbounds d .= i0vec .* exp.(-m)
        XenaRecon.bwd2d!(gvec, d .- cvec, g, subs[k]; gpu = gpu)
        @inbounds x .= max.(x .+ eta .* gvec ./ svec[k], 0.0f0)
        clamp!(x, 0.0f0, xmax)
    end
    return x
end

function voxel_decompose!(B1::Array{Float32,3}, B2::Array{Float32,3},
                          Mu::Array{Float32,4}, A::Matrix{Float64},
                          wbin::Vector{Float64})
    N1, N2, nr, nb = size(Mu)
    Threads.@threads for idx in 1:(N1 * N2 * nr)
        a = (idx - 1) % N1 + 1
        b = (idx - 1) ÷ N1 % N2 + 1
        r = (idx - 1) ÷ (N1 * N2) + 1
        pk = zeros(Float64, nb)
        ok = false
        for k in 1:nb
            pk[k] = Mu[a, b, r, k]
            isfinite(pk[k]) || (pk[k] = 0.0)
            pk[k] > 0 && (ok = true)
        end
        if !ok
            B1[a, b, r] = 0.0f0
            B2[a, b, r] = 0.0f0
            continue
        end
        b1, b2, _ = LinearIntegrals._nnls2(pk, wbin, A)
        B1[a, b, r] = Float32(b1)
        B2[a, b, r] = Float32(b2)
    end
    return B1, B2
end

function main(args::Vector{String})
    dat_dir = "../out_container_800m_prod"
    solver = "tosem"; iters = 20; N = 256; voxel = 0.0
    lambda = 3e-4; nsub = 6; chunk = 24
    source = "raw"; basis = ""; eta = 0.3
    rows = ""; outdir = ""; no_gpu = false; spec_path = ""
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--solver" && i < length(args); solver = args[i+1]; i += 1
        elseif a == "--iters" && i < length(args); iters = parse(Int, args[i+1]); i += 1
        elseif a == "--n" && i < length(args); N = parse(Int, args[i+1]); i += 1
        elseif a == "--voxel" && i < length(args); voxel = parse(Float64, args[i+1]); i += 1
        elseif a == "--lambda" && i < length(args); lambda = parse(Float64, args[i+1]); i += 1
        elseif a == "--subset" && i < length(args); nsub = parse(Int, args[i+1]); i += 1
        elseif a == "--chunk" && i < length(args); chunk = parse(Int, args[i+1]); i += 1
        elseif a == "--basis" && i < length(args); basis = args[i+1]; i += 1
        elseif a == "--source" && i < length(args); source = args[i+1]; i += 1
        elseif a == "--eta" && i < length(args); eta = parse(Float64, args[i+1]); i += 1
        elseif a == "--rows" && i < length(args); rows = args[i+1]; i += 1
        elseif a == "--out" && i < length(args); outdir = args[i+1]; i += 1
        elseif a == "--spectrum" && i < length(args); spec_path = args[i+1]; i += 1
        elseif a == "--no-gpu"; no_gpu = true
        elseif !startswith(a, "--"); dat_dir = a
        end
        i += 1
    end

    source in ("raw", "stage2") || error("--source must be raw or stage2")
    isempty(basis) && (basis = source == "raw" ? (solver == "tosem" ? "bins" : "p_eff") : "b1b2")
    basis in ("b1b2", "p_eff", "bins") || error("--basis must be b1b2, p_eff or bins")
    solver in ("tosem", "fista", "osem", "mlem", "fbp") || error("unknown solver: $solver")
    (solver == "tosem" && source != "raw") &&
        error("tosem needs --source raw (works on raw counts and flat)")
    (basis == "bins" && solver != "tosem") &&
        error("--basis bins requires --solver tosem")

    println("== XENA stage-4: 3D volume reconstruction + material map ==")
    println("dat dir: ", dat_dir, "  solver: ", solver,
            "  source: ", source, "  basis: ", basis)

    analyzed = joinpath(dat_dir, "analyzed")
    if source == "stage2"
        fn = basis == "b1b2" ? "B1.npy" : "p_eff.npy"
        isfile(joinpath(analyzed, fn)) ||
            error("no $(joinpath(analyzed, fn)) — run linear_integrals.jl (stage 2) first")
    end
    isfile(joinpath(analyzed, "gt_rho.npy")) ||
        error("no $(joinpath(analyzed, "gt_rho.npy")) — run tools/extract_gt.py first")

    flat_path = joinpath(dat_dir, "flat.dat")
    flatf = XenaDat.load_dat(flat_path)
    files = sort(filter(x -> occursin(r"^view_\d+\.dat$", basename(x)),
                        readdir(dat_dir; join=true)))
    isempty(files) && error("no view_*.dat files in $dat_dir")
    frames = Vector{XenaDat.XenaFrame}(undef, length(files))
    Threads.@threads for j in eachindex(files)
        frames[j] = XenaDat.load_dat(files[j])
    end
    order = sortperm([Int(f.hdr.view_idx) for f in frames]); frames = frames[order]
    V = length(frames)
    nu, nv = Int(flatf.hdr.nu), Int(flatf.hdr.nv)
    nb = Int(flatf.hdr.nb)
    mag = flatf.hdr.sdd_mm / flatf.hdr.sod_mm
    ds = flatf.hdr.pitch_mm / mag
    angles = [-deg2rad(Float64(f.hdr.theta_deg)) for f in frames]

    counts = cat([f.counts_total for f in frames]...; dims = 4)
    wc = dropdims(sum(Float64.(counts); dims = 3); dims = 3)

    nview = [Float64(f.hdr.n_events) for f in frames]
    nflat = Float64(flatf.hdr.n_events)
    flatd = Float64.(flatf.counts_total)
    i0bb = dropdims(sum(flatd; dims = 3); dims = 3)
    i0bin = flatd

    if basis == "bins"
        nch_data = nb
    elseif basis == "b1b2"
        nch_data = 2
    else
        nch_data = 1
    end

    p = nothing
    wr = nothing
    B1d = nothing
    B2d = nothing
    starved = nothing

    if source == "raw"
        if basis == "p_eff"
            p, wr = XenaVol.broadband_p(counts, flatf.counts_total, nview, nflat)
            B1d = p
            B2d = p
        elseif basis == "bins"
            B1d = nothing
        else
            h = 0.5
            p4 = zeros(Float64, nu, nv, nb, V)
            w4 = zeros(Float64, nu, nv, nb, V)
            for v in 1:V
                sc = nview[v] / nflat
                p4[:, :, :, v] .= -log.((Float64.(counts[:, :, :, v]) .+ h) ./
                                        (flatd .* sc .+ h))
                w4[:, :, :, v] .= Float64.(counts[:, :, :, v]) .+ h
            end
            isempty(spec_path) &&
                (spec_path = joinpath(dirname(abspath(dat_dir)), "configs", "spectrum_meV.txt"))
            spec = LinearIntegrals.load_spectrum(spec_path)
            Eref = Float64(flatf.hdr.eref_kev)
            edges = collect(Float64, flatf.hdr.bin_edges_kev)
            bm = LinearIntegrals.basis_matrix(spec, edges; Eref = Eref)
            out = LinearIntegrals.decompose_views(p4, w4, nothing,
                                                   bm.A, bm.C, bm.F1, bm.F2)
            B1d = Float64.(out.B1)
            B2d = Float64.(out.B2)
            wr = wc .+ 0.5
        end
    else
        B1d = XenaVol.load_npy_any(joinpath(analyzed, basis == "b1b2" ? "B1.npy" : "p_eff.npy"))
        B2d = basis == "b1b2" ? XenaVol.load_npy_any(joinpath(analyzed, "B2.npy")) : B1d
        starved = XenaVol.load_npy_any(joinpath(analyzed, "starved.npy"))
        wr = wc
    end

    if isempty(rows)
        row_list = collect(1:nv)
    else
        a, b = parse.(Int, split(rows, ":"))
        row_list = collect(a:b)
    end
    nrows = length(row_list)
    U = nu

    gt_rho = XenaVol.load_npy_any(joinpath(analyzed, "gt_rho.npy"))
    gt_mat = XenaVol.load_npy_any(joinpath(analyzed, "gt_mat.npy"))
    gt_mu = XenaVol.load_npy_any(joinpath(analyzed, "gt_mu_over_rho.npy"))
    gt_E = vec(XenaVol.load_npy_any(joinpath(analyzed, "gt_energies_keV.npy")))
    gt_dens = vec(XenaVol.load_npy_any(joinpath(analyzed, "gt_densities.npy")))
    gt_vox = Float64(XenaVol.load_npy_any(joinpath(analyzed, "gt_voxel_mm.npy")))
    grid_mm = vec(XenaVol.load_npy_any(joinpath(analyzed, "gt_grid_mm.npy")))
    mat_names = readlines(joinpath(analyzed, "gt_materials.txt"))

    isempty(spec_path) &&
        (spec_path = joinpath(dirname(abspath(dat_dir)), "configs", "spectrum_meV.txt"))
    spec = LinearIntegrals.load_spectrum(spec_path)
    Eref = Float64(flatf.hdr.eref_kev)
    edges = collect(Float64, flatf.hdr.bin_edges_kev)
    wspec = spec.density
    nmat = size(gt_mu, 1) - 1
    muen = [sum(wspec .* [XenaVol.interp_loglog(E, gt_E, gt_mu[m + 1, :]) for E in spec.E]) /
            max(sum(wspec), 1e-30) for m in 1:nmat]
    Emean = sum(wspec .* spec.E) / max(sum(wspec), 1e-30)
    bm = LinearIntegrals.basis_matrix(spec, edges; Eref = Eref)
    wbin = vec(sum(bm.C; dims = 2))
    wbin ./= maximum(wbin)

    if voxel <= 0
        voxel = 2 * (maximum(grid_mm[1:2]) / 2 + 8 * ds) / N
    end
    println("grid: $N x $N x $nrows @ $(round(voxel; digits=2)) mm voxels, ",
            "U=$U rays @ ds=$(round(ds; digits=2)) mm, V=$V views, ",
            "chunk=$chunk rows")

    alpha = nothing
    vpts = nothing
    if basis in ("b1b2", "bins")
        alpha, fit_rms = XenaVol.gt_basis_alpha(spec, Eref, gt_E, gt_mu)
        println("material basis (Eref=$(round(Eref)) keV, mean E=$(round(Emean; sigdigits=4)) keV):")
        for m in 1:nmat
            println("  ", rpad(mat_names[m + 1], 14),
                    " alpha=(", rpad(round(alpha[1, m]; sigdigits = 3), 8), ", ",
                    rpad(round(alpha[2, m]; sigdigits = 3), 8),
                    ") cm^2/g  fit_rms=", round(fit_rms[m]; sigdigits = 3),
                    "  rho_nom=", round(gt_dens[m + 1]; sigdigits = 4),
                    "  b_point=", round(0.1 * gt_dens[m + 1] * (alpha[1, m] + alpha[2, m]); sigdigits = 3))
        end
    end
    if basis == "p_eff"
        vpts = 0.1 .* muen .* gt_dens[2:end]
        println("material dictionary (broadband, mean E=$(round(Emean; sigdigits=4)) keV):")
        for m in 1:nmat
            println("  ", rpad(mat_names[m + 1], 14),
                    " mu/rho=", round(muen[m]; sigdigits = 4), " cm^2/g",
                    "  rho_nom=", round(gt_dens[m + 1]; sigdigits = 4),
                    "  b_point=", round(vpts[m]; sigdigits = 4), " 1/mm")
        end
    end

    nch = basis == "bins" ? nb : nch_data
    S_ch = nch * chunk
    g_ch = XenaRecon.ReconGeom(N, U, V, S_ch, Float64(voxel), ds, angles)
    gpu = nothing
    devname = ""
    if !no_gpu
        XenaGPU.init_vulkan_env!()
        ok, why = XenaGPU.canary_ok()
        if ok
            gpu = try
                p = GpuProj(g_ch)
                devname = p.ctx.device_name
                (fwd = (y, x, vm) -> gpu_fwd!(p, y, x, vm),
                 bwd = (o, y, vm) -> gpu_bwd!(p, o, y, vm))
            catch e
                @warn "GPU projectors failed — CPU fallback" exception = e
                nothing
            end
        else
            @info "XenaGPU: $why — CPU projectors"
        end
    end
    if gpu === nothing && Threads.nthreads() == 1
        @warn "CPU path with 1 thread: run with `julia -t 8 ...` for reasonable speed"
    end
    println("projectors: ",
            gpu === nothing ? "CPU ($(Threads.nthreads()) threads)" : "GPU: $devname")

    B1v = basis == "bins" ? zeros(Float32, N, N, nrows) :
          zeros(Float32, N, N, nrows)
    B2v = (basis == "b1b2" || basis == "bins") ? zeros(Float32, N, N, nrows) : B1v
    Muv = basis == "bins" ? zeros(Float32, N, N, nrows, nb) : nothing
    nchunks = cld(nrows, chunk)
    ny = S_ch * U * V
    t0 = time()
    for c in 1:nchunks
        r0 = (c - 1) * chunk + 1
        r1 = min(r0 + chunk - 1, nrows)
        yval = zeros(Float32, ny)
        ymask = zeros(Float32, ny)
        wgt = zeros(Float32, ny)
        cvec = zeros(Float32, ny)
        i0vec = zeros(Float32, ny)
        nvalid = 0
        for li in 1:(r1 - r0 + 1), ch in 1:nch, iv in 1:V, iu in 1:U
            row = row_list[r0 + li - 1]
            is = (li - 1) * nch + (ch - 1)
            idx = is + 1 + S_ch * ((iu - 1) + U * (iv - 1))
            sc = nview[iv] / nflat
            if basis == "bins"
                cval = Float64(counts[iu, row, ch, iv])
                ival = i0bin[iu, row, ch] * sc
                if ival > 0
                    cvec[idx] = Float32(cval)
                    i0vec[idx] = Float32(ival)
                    nvalid += 1
                end
            else
                pv = ch == 1 ? B1d[iu, row, iv] : B2d[iu, row, iv]
                w = wr[iu, row, iv]
                ok = isfinite(pv) && (starved === nothing || !starved[iu, row, iv])
                if ok
                    yval[idx] = Float32(pv)
                    ymask[idx] = 1.0f0
                    wgt[idx] = Float32(w)
                    nvalid += 1
                end
            end
        end
        x = zeros(Float32, S_ch * N * N)
        if solver == "tosem"
            fill!(x, 1f-4)
            tosem!(x, cvec, i0vec, g_ch; iters = iters, nsub = nsub, gpu = gpu,
                   eta = Float32(eta), xmax = Float32(0.5))
        elseif solver == "fista"
            XenaRecon.fista_tv!(x, yval, wgt, g_ch; iters = iters,
                                lambda = lambda, gpu = gpu)
        elseif solver == "osem"
            fill!(x, 0.05f0)
            XenaRecon.osem!(x, yval, ymask, g_ch; iters = iters, nsub = nsub, gpu = gpu)
        elseif solver == "mlem"
            fill!(x, 0.05f0)
            XenaRecon.mlem!(x, yval, ymask, g_ch; iters = iters, gpu = gpu)
        elseif solver == "fbp"
            XenaRecon.fbp!(x, yval, g_ch; gpu = gpu)
        end
        for li in 1:(r1 - r0 + 1), ch in 1:nch, b in 0:(N-1), a in 0:(N-1)
            is = (li - 1) * nch + (ch - 1)
            v = x[is + 1 + S_ch * (a + N * b)]
            if basis == "bins"
                Muv[a + 1, b + 1, r0 + li - 1, ch] = v
            elseif ch == 1
                B1v[a + 1, b + 1, r0 + li - 1] = v
            else
                B2v[a + 1, b + 1, r0 + li - 1] = v
            end
        end
        println("chunk ", c, "/", nchunks, ": rows ", row_list[r0], "..", row_list[r1],
                "  valid rays ", nvalid, "/", (r1 - r0 + 1) * U * V * nch,
                "  t=", round(time() - t0; digits = 1), " s")
    end
    t_rec = time() - t0

    if basis == "bins"
        voxel_decompose!(B1v, B2v, Muv, bm.A, wbin)
        s1 = filter(isfinite, vec(B1v)); s2 = filter(isfinite, vec(B2v))
        println("voxel basis decomposition: B1 range [",
                isempty(s1) ? "-" : round(minimum(s1); sigdigits = 3), ", ",
                isempty(s1) ? "-" : round(maximum(s1); sigdigits = 3),
                "]  B2 range [",
                isempty(s2) ? "-" : round(minimum(s2); sigdigits = 3), ", ",
                isempty(s2) ? "-" : round(maximum(s2); sigdigits = 3), "]")
    end

    vz = Float32.([(row - (nv - 1) / 2) * flatf.hdr.pitch_mm / mag for row in row_list])
    gx = [(a - (N - 1) / 2) * voxel for a in 0:(N-1)]
    gy = [(b - (N - 1) / 2) * voxel for b in 0:(N-1)]

    mat_vol = nothing
    rho_vol = nothing
    resid_vol = nothing
    if basis == "p_eff"
        mat_vol, rho_vol, resid_vol =
            XenaVol.classify_voxels_1d(B1v, vpts, gt_dens[2:end])
    else
        degenerate = maximum(alpha[1, :]) <= 0.05 * maximum(alpha[2, :])
        if degenerate
            vpts2 = 0.1 .* gt_dens[2:end] .* alpha[2, :]
            println("photoelectric basis negligible at these energies: ",
                    "classifying on B2 (Compton)")
            mat_vol, rho_vol, resid_vol =
                XenaVol.classify_voxels_1d(B2v, vpts2, gt_dens[2:end])
        else
            mat_vol, rho_vol, resid_vol =
                XenaVol.classify_voxels(B1v, B2v, alpha, gt_dens[2:end])
        end
    end

    out = isempty(outdir) ? joinpath(analyzed, "recon3d") : outdir
    mkpath(out)
    if basis == "b1b2"
        XenaDat.save_npy(joinpath(out, "B1_vol.npy"), B1v)
        XenaDat.save_npy(joinpath(out, "B2_vol.npy"), B2v)
    elseif basis == "bins"
        XenaDat.save_npy(joinpath(out, "mu_bin_vol.npy"), Muv)
        XenaDat.save_npy(joinpath(out, "B1_vol.npy"), B1v)
        XenaDat.save_npy(joinpath(out, "B2_vol.npy"), B2v)
    else
        XenaDat.save_npy(joinpath(out, "mu_eff_vol.npy"), B1v)
    end
    XenaDat.save_npy(joinpath(out, "mat_vol.npy"), mat_vol)
    XenaDat.save_npy(joinpath(out, "rho_vol.npy"), rho_vol)
    XenaDat.save_npy(joinpath(out, "resid_vol.npy"), resid_vol)
    XenaDat.save_npy(joinpath(out, "z_mm.npy"), vz)
    XenaDat.save_npy(joinpath(out, "voxel_mm.npy"), Float64[voxel])
    XenaDat.save_npy(joinpath(out, "N.npy"), Int32[N])

    lines = String[]
    push!(lines, "XENA stage-4: 3D volume reconstruction report")
    push!(lines, "dat_dir: $(dat_dir)  solver: $(solver)  source: $(source)  basis: $(basis)")
    push!(lines, "projectors: $(gpu === nothing ? "CPU ($(Threads.nthreads()) threads)" : "GPU: $(devname)")")
    push!(lines, "grid: $(N) x $(N) x $(nrows) @ $(round(voxel; digits=2)) mm  ds=$(round(ds; digits=2)) mm  V=$(V) views")
    push!(lines, "rows: $(row_list[1]):$(row_list[end])  z_mm: [$(round(vz[1]; digits=1)), $(round(vz[end]; digits=1))]  step $(round(abs(vz[2] - vz[1]); digits=2)) mm")
    push!(lines, "iters: $(iters)  lambda: $(lambda)  chunk: $(chunk) rows")
    push!(lines, "t_recon_s: $(round(t_rec; digits=2))")
    push!(lines, "x_axis_mm: [$(round(gx[1]; digits=1)), $(round(gx[end]; digits=1))]  y_axis_mm: [$(round(gy[1]; digits=1)), $(round(gy[end]; digits=1))]")
    push!(lines, "B2 volume range: [$(round(minimum(B2v); sigdigits=3)), $(round(maximum(B2v); sigdigits=3))]")

    rho_gs, mat_gs = XenaVol.sample_gt(gt_rho, gt_mat, gt_vox, gx, gy,
                                       Vector{Float64}(vz))
    obj = mat_gs .!= UInt8(0)
    cen = [hypot(gx[a], gy[b]) <= 0.98 * (U / 2) * ds
           for b in 1:N, a in 1:N]
    cen3 = cen[:, :, 1] .& obj
    noc = .!cen[:, :, 1] .& obj
    nobj = count(obj)
    push!(lines, "gt validation: object voxels = $(nobj) / $(length(obj))")
    println("gt validation: object voxels = ", nobj, " / ", length(obj))

    if basis == "p_eff"
        mueff_g = zeros(Float32, size(rho_gs))
        for idx in eachindex(mat_gs)
            m = Int(mat_gs[idx])
            m == 0 && continue
            mueff_g[idx] = 0.1f0 * rho_gs[idx] * muen[m]
        end
        for (label, mask) in [("object", obj), ("object+centralFOV", cen3),
                              ("object-outsideFOV", noc)]
            count(mask) == 0 && continue
            c = XenaVol.pearson(B1v, mueff_g, mask)
            r = XenaVol.rmse_masked(B1v, mueff_g, mask)
            push!(lines, "  [$label] mu_eff: corr=$(round(c; digits=3)) rmse=$(round(r; sigdigits=3)) 1/mm")
            println("  [$label] mu_eff corr=", round(c; digits=3),
                    "  rmse=", round(r; sigdigits=3), " 1/mm")
        end
    else
        b1g = zeros(Float32, size(rho_gs))
        b2g = zeros(Float32, size(rho_gs))
        for idx in eachindex(mat_gs)
            m = Int(mat_gs[idx])
            m == 0 && continue
            b1g[idx] = 0.1f0 * rho_gs[idx] * alpha[1, m]
            b2g[idx] = 0.1f0 * rho_gs[idx] * alpha[2, m]
        end
        for (label, mask) in [("object", obj), ("object+centralFOV", cen3),
                              ("object-outsideFOV", noc)]
            count(mask) == 0 && continue
            c1 = XenaVol.pearson(B1v, b1g, mask)
            c2 = XenaVol.pearson(B2v, b2g, mask)
            r1 = XenaVol.rmse_masked(B1v, b1g, mask)
            r2 = XenaVol.rmse_masked(B2v, b2g, mask)
            push!(lines, "  [$label] B1: corr=$(round(c1; digits=3)) rmse=$(round(r1; sigdigits=3))  " *
                         "B2: corr=$(round(c2; digits=3)) rmse=$(round(r2; sigdigits=3))")
            println("  [$label] B1 corr=", round(c1; digits=3),
                    "  B2 corr=", round(c2; digits=3))
        end
    end

    conf = zeros(Int, nmat + 1, nmat + 1)
    for idx in eachindex(mat_gs)
        obj[idx] || continue
        conf[Int(mat_gs[idx]) + 1, Int(mat_vol[idx]) + 1] += 1
    end
    acc = 0
    for m in 1:nmat
        acc += conf[m + 1, m + 1]
    end
    push!(lines, "  classification accuracy (object): $(round(100acc / max(nobj, 1); digits=1))%")
    println("  classification accuracy: ", round(100acc / max(nobj, 1); digits=1), "%")
    push!(lines, "  per-material IoU (gt vs recon):")
    for m in 1:nmat
        inter = conf[m + 1, m + 1]
        gtm = sum(conf[m + 1, :])
        prd = sum(conf[:, m + 1])
        iou = (gtm + prd - inter) > 0 ? inter / (gtm + prd - inter) : NaN
        push!(lines, "    $(rpad(mat_names[m + 1], 14)) gt=$(gtm)  pred=$(prd)  inter=$(inter)  IoU=$(round(iou; digits=3))")
        println("    ", rpad(mat_names[m + 1], 14), " IoU=", round(iou; digits=3))
    end
    push!(lines, "  confusion (rows=gt, cols=pred):")
    push!(lines, "         " * join((lpad(s, 12) for s in mat_names), ""))
    for g in 1:(nmat + 1)
        push!(lines, "  " * rpad(mat_names[g], 7) *
                   join((lpad(conf[g, p], 12) for p in 1:(nmat + 1)), ""))
    end
    sdiff = Float64[]
    for idx in eachindex(mat_gs)
        obj[idx] || continue
        g = Int(mat_gs[idx])
        g == 0 && continue
        Int(mat_vol[idx]) == g && push!(sdiff, rho_vol[idx] - rho_gs[idx])
    end
    if !isempty(sdiff)
        rmse_rho = sqrt(sum(abs2, sdiff) / length(sdiff))
        push!(lines, "  density RMSE (correct voxels): $(round(rmse_rho; sigdigits=3)) g/cm^3  n=$(length(sdiff))  bias=$(round(sum(sdiff) / length(sdiff); sigdigits=3))")
        println("  density RMSE: ", round(rmse_rho; sigdigits=3),
                " g/cm^3 (n=", length(sdiff), ")")
    end

    open(joinpath(out, "recon3d_report.txt"), "w") do io
        println.(io, lines)
    end
    println("outputs -> ", out)
    println("reconstruction time: ", round(t_rec; digits=2), " s")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
