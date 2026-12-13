include(joinpath(@__DIR__, "flat_dark_correction.jl"))

module LinearIntegrals

using LinearAlgebra: I, dot, svdvals

export Spectrum, load_spectrum, with_response, basis_matrix, decompose,
       decompose_views, linear_integrals, predict_p, f_photo, f_compton,
       kn_total, bias_report

const RE2_CM2 = 7.940787e-26
const ME_KEV  = 511.0

f_photo(E::Real; Eref::Real=300.0) = (Eref / E)^3

function kn_total(E_kev::Real)
    α = E_kev / ME_KEV
    t1 = (1 + α) / α^2 * (2(1 + α) / (1 + 2α) - log1p(2α) / α)
    t2 = log1p(2α) / (2α)
    t3 = (1 + 3α) / (1 + 2α)^2
    return 2π * RE2_CM2 * (t1 + t2 - t3)
end

f_compton(E::Real; Eref::Real=300.0) = kn_total(E) / kn_total(Eref)

struct Spectrum
    E::Vector{Float64}
    density::Vector{Float64}
    function Spectrum(E::Vector{<:Real}, density::Vector{<:Real})
        length(E) == length(density) || error("E and density lengths differ")
        length(E) >= 2 || error("need >= 2 grid points")
        all(i -> E[i] < E[i+1], 1:length(E)-1) || error("E must be strictly ascending")
        all(d -> d >= 0, density) || error("density must be non-negative")
        new(Float64.(E), Float64.(density))
    end
end

function load_spectrum(path::AbstractString)
    E = Float64[]; S = Float64[]
    for line in eachline(path)
        line = strip(line)
        (isempty(line) || startswith(line, "#")) && continue
        parts = split(line)
        length(parts) >= 2 || error("$(basename(path)): bad line: $line")
        push!(E, parse(Float64, parts[1]))
        push!(S, parse(Float64, parts[2]))
    end
    return Spectrum(E, S)
end

function with_response(spec::Spectrum; res_pct::Real)
    res_pct > 0 || return spec
    σ = Float64(res_pct) / 100
    x = log.(spec.E)
    d = zeros(length(x))
    for n in eachindex(x)
        w = spec.density[n]
        w == 0 && continue
        @inbounds for m in eachindex(x)
            dx = x[m] - x[n]
            d[m] += w * exp(-dx^2 / (2σ^2))
        end
    end
    d .*= sum(spec.density) / max(sum(d), eps())
    return Spectrum(spec.E, d)
end

function bin_weights(spec::Spectrum, edges::Vector{<:Real})
    nb = length(edges) - 1
    nb >= 1 || error("need >= 1 bin")
    C = zeros(nb, length(spec.E))
    for k in 1:nb
        s = 0.0
        for m in eachindex(spec.E)
            inbin = spec.E[m] >= edges[k] && (k < nb ? spec.E[m] < edges[k+1]
                                                   : spec.E[m] <= edges[k+1])
            if inbin
                C[k, m] = spec.density[m]
                s += spec.density[m]
            end
        end
        s > 0 || error("bin $k ([$(edges[k]), $(edges[k+1])] keV) has zero spectral weight")
        C[k, :] ./= s
    end
    return C
end

function basis_matrix(spec::Spectrum, edges::Vector{<:Real}; Eref::Real=300.0)
    C = bin_weights(spec, edges)
    F1 = [f_photo(E; Eref) for E in spec.E]
    F2 = [f_compton(E; Eref) for E in spec.E]
    nb = size(C, 1)
    A = zeros(nb, 2)
    for k in 1:nb
        A[k, 1] = dot(C[k, :], F1)
        A[k, 2] = dot(C[k, :], F2)
    end
    s = svdvals(A)
    condA = s[1] / s[end]
    return (A = A, C = C, F1 = F1, F2 = F2, condA = condA)
end

function predict_p(C::AbstractMatrix, F1, F2, b1::Real, b2::Real)
    T = C * exp.(-b1 .* F1 .- b2 .* F2)
    @. T = max(T, 1e-300)
    return .-log.(T)
end

function _nnls2(p_k, w_k, A)
    m11 = m12 = m22 = r1 = r2 = 0.0
    for k in eachindex(p_k)
        ww = w_k[k]^2
        ww == 0 && continue
        a1, a2, pk = A[k, 1], A[k, 2], p_k[k]
        m11 += ww * a1^2; m12 += ww * a1 * a2; m22 += ww * a2^2
        r1 += ww * a1 * pk; r2 += ww * a2 * pk
    end
    det = m11 * m22 - m12^2
    b1 = 0.0; b2 = 0.0
    if det > 1e-14 * max(m11 * m22, 1e-300)
        b1 = (m22 * r1 - m12 * r2) / det
        b2 = (m11 * r2 - m12 * r1) / det
    end
    clamped = b1 < 0 || b2 < 0
    if b1 < 0 && b2 < 0
        b1 = 0.0; b2 = 0.0
    elseif b1 < 0
        b1 = 0.0; b2 = max(0.0, r2 / max(m22, 1e-300))
    elseif b2 < 0
        b2 = 0.0; b1 = max(0.0, r1 / max(m11, 1e-300))
    end
    return (b1, b2, clamped)
end

function _coarsen(C::AbstractMatrix, F1, F2, n::Int=32)
    nb, nE = size(C)
    n = min(n, nE)
    cuts = round.(Int, range(1, nE + 1, length = n + 1))
    Cc = zeros(nb, n); F1c = zeros(n); F2c = zeros(n)
    for c in 1:n
        lo = cuts[c]; hi = c < n ? cuts[c+1] - 1 : nE
        hi = max(hi, lo)
        Cc[:, c] .= vec(sum(C[:, lo:hi]; dims=2))
        Wm = vec(sum(C[:, lo:hi]; dims=1))
        sw = sum(Wm)
        if sw > 0
            F1c[c] = dot(Wm, F1[lo:hi]) / sw
            F2c[c] = dot(Wm, F2[lo:hi]) / sw
        else
            F1c[c] = 1.0; F2c[c] = 1.0
        end
    end
    return Cc, F1c, F2c
end

function _grid_init(p_k, w_k, A, Cc, F1c, F2c)
    nb = length(p_k)
    b1max = 1e-3; b2max = 1e-3
    for k in 1:nb
        A[k, 1] > 1e-12 && (b1max = max(b1max, 4 * p_k[k] / A[k, 1]))
        A[k, 2] > 1e-12 && (b2max = max(b2max, 4 * p_k[k] / A[k, 2]))
    end
    g1 = vcat(0.0, 10 .^ range(log10(1e-3), log10(b1max), length=15))
    g2 = vcat(0.0, 10 .^ range(log10(1e-3), log10(b2max), length=15))
    blin = _nnls2(p_k, w_k, A)
    best = (blin[1], blin[2], Inf)
    for b1 in g1, b2 in g2
        T = Cc * exp.(-b1 * F1c .- b2 * F2c)
        @. T = max(T, 1e-300)
        cost = sum(abs2, w_k[k] * (p_k[k] + log(T[k])) for k in 1:nb)
        cost < best[3] && (best = (b1, b2, cost))
    end
    return (best[1], best[2], blin[1], blin[2], blin[3])
end

function _gn!(b, p_k, w_k, C, F1, F2; maxiter::Int, atol::Float64)
    converged = false
    for _ in 1:maxiter
        e = exp.(-b[1] * F1 .- b[2] * F2)
        T = C * e
        @. T = max(T, 1e-300)
        y = .-log.(T)
        J1 = (C * (F1 .* e)) ./ T
        J2 = (C * (F2 .* e)) ./ T
        m11 = m12 = m22 = g1 = g2 = 0.0
        for k in eachindex(p_k)
            wk = w_k[k]
            wk == 0 && continue
            rk = (p_k[k] - y[k]) * wk
            j1 = J1[k] * wk; j2 = J2[k] * wk
            m11 += j1^2; m12 += j1 * j2; m22 += j2^2
            g1 += j1 * rk; g2 += j2 * rk
        end
        λ = 1e-10 * (m11 + m22)
        m11l = m11 + λ; m22l = m22 + λ
        detl = m11l * m22l - m12^2
        detl > 0 || return (b, false)
        δ1 = (m22l * g1 - m12 * g2) / detl
        δ2 = (m11l * g2 - m12 * g1) / detl
        b[1] = max(b[1] + δ1, 0.0)
        b[2] = max(b[2] + δ2, 0.0)
        hypot(δ1, δ2) < atol && ((converged = true); break)
    end
    return (b, converged)
end

function decompose(p::AbstractArray{<:Real,3}, A::AbstractMatrix,
                   C::AbstractMatrix, F1, F2;
                   weights=nothing, mask=nothing,
                   refine::Bool=true, maxiter::Int=40, atol::Float64=1e-11)
    nu, nv, nb = size(p)
    size(A) == (nb, 2) || error("A must be [nb×2] with nb=size(p,3); got $(size(A)) for nb=$nb")
    (size(C, 1) == nb && length(F1) == length(F2) == size(C, 2)) ||
        error("C/F1/F2 inconsistent with nb")
    if weights !== nothing
        size(weights) == (nu, nv, nb) || error("weights must be [u,v,bin]")
    end
    excluded = mask === nothing ? falses(nu, nv) : Array{Bool}(mask)
    size(excluded) == (nu, nv) || error("mask must be [u,v]")

    B1 = fill(NaN, nu, nv); B2 = fill(NaN, nu, nv)
    B1l = fill(NaN, nu, nv); B2l = fill(NaN, nu, nv)
    pef = fill(NaN, nu, nv)
    res = fill(NaN, nu, nv, nb)
    clamped = falses(nu, nv); nonconv = falses(nu, nv)

    Cc, F1c, F2c = _coarsen(C, F1, F2)
    ones_w = ones(nb)
    b = zeros(2)

    @inbounds for v in 1:nv, u in 1:nu
        excluded[u, v] && continue
        pk = @view p[u, v, :]
        wk = weights === nothing ? ones_w : @view weights[u, v, :]
        gi = _grid_init(pk, wk, A, Cc, F1c, F2c)
        B1l[u, v] = gi[3]; B2l[u, v] = gi[4]
        clamped[u, v] = gi[5]
        if refine
            b[1] = gi[1]; b[2] = gi[2]
            b, conv = _gn!(b, pk, wk, C, F1, F2; maxiter, atol)
            nonconv[u, v] = !conv
        else
            b[1] = gi[1]; b[2] = gi[2]
        end
        B1[u, v] = b[1]; B2[u, v] = b[2]
        pef[u, v] = b[1] + b[2]
        ŷ = predict_p(C, F1, F2, b[1], b[2])
        for k in 1:nb
            res[u, v, k] = pk[k] - ŷ[k]
        end
    end
    return (B1 = B1, B2 = B2, B1_lin = B1l, B2_lin = B2l,
            p_eff = pef, residual = res,
            clamped = clamped, nonconverged = nonconv, excluded = excluded)
end

function decompose_views(pV::AbstractArray{<:Real,4}, wV, masks, A, C, F1, F2;
                         refine::Bool=true, maxiter::Int=40, atol::Float64=1e-11)
    nu, nv, nb, V = size(pV)
    outs = Vector{Any}(undef, V)
    Threads.@threads for v in 1:V
        pv = Float64.(pV[:, :, :, v])
        wv = wV === nothing ? nothing : Float64.(wV[:, :, :, v])
        mv = masks === nothing ? nothing : masks[:, :, v]
        outs[v] = decompose(pv, A, C, F1, F2; weights = wv, mask = mv,
                            refine = refine, maxiter = maxiter, atol = atol)
    end
    cat3(f) = cat([f(o) for o in outs]...; dims = 3)
    cat4(f) = cat([f(o) for o in outs]...; dims = 4)
    return (B1 = cat3(o -> o.B1), B2 = cat3(o -> o.B2),
            p_eff = cat3(o -> o.p_eff), residual = cat4(o -> o.residual),
            B1_lin = cat3(o -> o.B1_lin), B2_lin = cat3(o -> o.B2_lin),
            clamped = cat3(o -> o.clamped), nonconverged = cat3(o -> o.nonconverged),
            excluded = cat3(o -> o.excluded))
end

function linear_integrals(; p, I=nothing, mask=nothing, edges, Eref,
                spec::Spectrum, res_pct::Real=0.0,
                refine::Bool=true, maxiter::Int=40, atol::Float64=1e-11)
    spec_eff = res_pct > 0 ? with_response(spec; res_pct) : spec
    bm = basis_matrix(spec_eff, edges; Eref=Eref)
    weights = I === nothing ? nothing : sqrt.(max.(Float64.(I), 0.0))
    out = decompose(p, bm.A, bm.C, bm.F1, bm.F2;
                    weights=weights, mask=mask, refine=refine,
                    maxiter=maxiter, atol=atol)
    return merge(out, (A = bm.A, condA = bm.condA, spectrum = spec_eff))
end

function bias_report(B::AbstractArray, Bref::AbstractArray)
    size(B) == size(Bref) || error("size mismatch")
    acc = Float64[]
    for i in eachindex(B)
        isfinite(B[i]) && isfinite(Bref[i]) && push!(acc, B[i] - Bref[i])
    end
    isempty(acc) && error("no finite elements to compare")
    return (mae = sum(abs, acc) / length(acc),
            maxae = maximum(abs, acc),
            bias = sum(acc) / length(acc))
end

end


using .XenaDat
using .XenaGPU
using .LinearIntegrals

const _NPY_RD = Dict("<f4" => Float32, "<f8" => Float64, "|b1" => Bool,
                     "<u4" => UInt32, "<i4" => Int32, "<u8" => UInt64,
                     "<i8" => Int64)

function load_npy(path::AbstractString)
    io = open(path, "r")
    magic = read(io, 6)
    magic == UInt8[0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59] ||
        error("$path: not an .npy file")
    skip(io, 2)
    hlen = read(io, UInt16)
    hdr = String(read(io, Int(hlen)))
    m = match(r"'descr'\s*:\s*'([^']*)'", hdr)
    m === nothing && error("$path: no descr in header")
    dt = m.captures[1]
    haskey(_NPY_RD, dt) || error("$path: unsupported dtype '$dt'")
    T = _NPY_RD[dt]
    m = match(r"'fortran_order'\s*:\s*(\w+)", hdr)
    fortran = m === nothing ? false : m.captures[1] == "True"
    fortran || error("$path: only fortran_order=True .npy supported (our writer)")
    m = match(r"'shape'\s*:\s*\(([^)]*)\)", hdr)
    shape = m === nothing ? () :
            tuple([parse(Int, x) for x in split(m.captures[1], ",")
                   if !isempty(strip(x))]...)
    A = Array{T}(undef, shape...)
    read!(io, A)
    close(io)
    return A
end

function stage2_gpu(pflat::Vector{Float32}, wflat::Vector{Float32},
                    starvflat::Vector{UInt32},
                    C::Matrix{Float64}, F1, F2, cand::Vector{Tuple{Float64,Float64}},
                    Ltab::Matrix{Float64}, dims::NTuple{3,Int}, nb::Int;
                    maxiter::Int = 40, atol::Float64 = 1e-11, refine::Bool = true)
    nu, nv, V = dims
    nrays = nu * nv * V
    nE = length(F1)
    ncand = length(cand)
    ctx = try
        XenaGPU.VkCtx()
    catch e
        @warn "XenaGPU: no usable Vulkan device — CPU fallback" exception = e
        return nothing
    end
    @info "XenaGPU: compute device = $(ctx.device_name)"
    k = XenaGPU.Kernel(ctx, joinpath(@__DIR__, "shaders", "xena_basis.spv"), 9, 48)
    nb <= 16 || error("kernel supports nb <= 16, got $nb")

    bP  = XenaGPU.GpuBuf(ctx, 4 * length(pflat)); XenaGPU.upload!(bP, pflat)
    bW  = XenaGPU.GpuBuf(ctx, 4 * length(wflat)); XenaGPU.upload!(bW, wflat)
    bSt = XenaGPU.GpuBuf(ctx, 4 * nrays);         XenaGPU.upload!(bSt, starvflat)
    Cm  = Float32.(vec(permutedims(C, (2, 1))))
    bC  = XenaGPU.GpuBuf(ctx, 4 * length(Cm));    XenaGPU.upload!(bC, Cm)
    Fif = Float32.(2 * nE)
    Fif[1:2:end] .= F1; Fif[2:2:end] .= F2
    bF  = XenaGPU.GpuBuf(ctx, 4 * length(Fif));   XenaGPU.upload!(bF, Fif)
    Lf  = Float32.(vec(Ltab))
    bL  = XenaGPU.GpuBuf(ctx, 4 * length(Lf));    XenaGPU.upload!(bL, Lf)
    Gf  = Float32.(2 * ncand)
    Gf[1:2:end] .= first.(cand); Gf[2:2:end] .= last.(cand)
    bG  = XenaGPU.GpuBuf(ctx, 4 * length(Gf));    XenaGPU.upload!(bG, Gf)
    bB  = XenaGPU.GpuBuf(ctx, 4 * 2 * nrays)
    bR  = XenaGPU.GpuBuf(ctx, 4 * nrays * nb)

    XenaGPU.bind!(ctx, k, [bP, bW, bSt, bC, bF, bL, bG, bB, bR])
    pc = UInt32[nb, nE, ncand, nrays, maxiter, refine ? 1 : 0, 0, 0,
                reinterpret(UInt32, Float32(atol)), 0, 0, 0]
    XenaGPU.dispatch!(ctx, k, nrays, Vector{UInt8}(reinterpret(UInt8, pc)))

    B = readback_f32(bB, 2 * nrays)
    R = readback_f32(bR, nrays * nb)
    B1 = reshape(B[1:2:end], nu, nv, V)
    B2 = reshape(B[2:2:end], nu, nv, V)
    residual = permutedims(permutedims(reshape(R, nb, nu, nv, V), (2, 3, 4, 1)),
                           (1, 2, 4, 3))
    return (B1 = B1, B2 = B2, residual = residual, device = ctx.device_name)
end

readback_f32(b, n) = copy(unsafe_wrap(Array{Float32}, Ptr{Float32}(b.ptr), n))

function main(args::Vector{String})
    dat_dir = "../out_container_800m_prod"
    spec_path = ""
    check = false; refine = true
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--check"; check = true
        elseif a == "--no-refine"; refine = false
        elseif a == "--spectrum" && i < length(args); global_spec = args[i+1]; spec_path = args[i+1]; i += 1
        elseif !startswith(a, "--"); dat_dir = a
        end
        i += 1
    end
    analyzed = joinpath(dat_dir, "analyzed")
    isfile(joinpath(analyzed, "p.npy")) ||
        error("no $(joinpath(analyzed, "p.npy")) — run flat_dark_correction.jl first")
    isempty(spec_path) &&
        (spec_path = joinpath(dirname(abspath(dat_dir)), "configs", "spectrum_meV.txt"))

    println("== XENA stage-2: spectral basis decomposition (Vulkan GPU + CPU) ==")
    println("dat dir: ", dat_dir)
    println("spectrum: ", spec_path)

    p = load_npy(joinpath(analyzed, "p.npy"))
    starved = load_npy(joinpath(analyzed, "starved.npy"))
    nu, nv, nb, V = size(p)
    println("p: $nu x $nv x $nb bins x $V views; starved: ",
            count(starved), " / ", nu * nv * V, " rays")

    flat_path = joinpath(dat_dir, "flat.dat")
    flatf = XenaDat.load_dat(flat_path)
    files = sort(filter(x -> occursin(r"^view_\d+\.dat$", basename(x)),
                        readdir(dat_dir; join=true)))
    frames = Vector{XenaDat.XenaFrame}(undef, length(files))
    Threads.@threads for j in eachindex(files)
        frames[j] = XenaDat.load_dat(files[j])
    end
    order = sortperm([Int(f.hdr.view_idx) for f in frames]); frames = frames[order]
    counts = cat([f.counts_total for f in frames]...; dims = 4)
    w = sqrt.(Float64.(counts))

    nflat = Float64(flatf.hdr.n_events)
    for v in 1:V
        nv_ev = Float64(frames[v].hdr.n_events)
        corr = log(nflat / nv_ev)
        p[:, :, :, v] .-= corr
    end
    println("exposure normalization: log(Nflat/Nview) per view = ",
            round(log(nflat / Float64(frames[1].hdr.n_events)); digits = 4))

    spec = LinearIntegrals.load_spectrum(spec_path)
    edges = collect(Float64, flatf.hdr.bin_edges_kev)
    Eref = Float64(flatf.hdr.eref_kev)
    bm = LinearIntegrals.basis_matrix(spec, edges; Eref = Eref)
    println("basis: A = ", round.(bm.A; digits = 4), "'  cond(A) = ",
            round(bm.condA; digits = 3), "  (Eref = $(round(Eref)) keV)")

    bt = (2.0, 1.5)
    ptest = reshape(LinearIntegrals.predict_p(bm.C, bm.F1, bm.F2, bt...), 1, 1, nb)
    rtest = LinearIntegrals.decompose(ptest, bm.A, bm.C, bm.F1, bm.F2)
    println("self-test: b=(2.0,1.5) -> recovered ($(round(rtest.B1[1,1]; digits=5)), ",
            "$(round(rtest.B2[1,1]; digits=5)))  err = ",
            round(hypot(rtest.B1[1,1] - 2, rtest.B2[1,1] - 1.5); digits = 6))

    t0 = time()
    XenaGPU.init_vulkan_env!()
    ok, why = XenaGPU.canary_ok()
    gpu = nothing
    if ok
        b1max = b2max = 1e-3
        for k in 1:nb
            bm.A[k, 1] > 1e-12 && (b1max = max(b1max, 4 * maximum(skipmissing(p[:, :, k, :])) / bm.A[k, 1]))
            bm.A[k, 2] > 1e-12 && (b2max = max(b2max, 4 * maximum(skipmissing(p[:, :, k, :])) / bm.A[k, 2]))
        end
        g1 = vcat(0.0, 10 .^ range(log10(1e-3), log10(b1max), length = 15))
        g2 = vcat(0.0, 10 .^ range(log10(1e-3), log10(b2max), length = 15))
        cand = [(a, b) for a in g1, b in g2][:]
        Ltab = zeros(nb, length(cand))
        for (c, (b1, b2)) in enumerate(cand)
            T = bm.C * exp.(-b1 .* bm.F1 .- b2 .* bm.F2)
            @. T = max(T, 1e-300)
            Ltab[:, c] .= .-log.(T)
        end
        pf = Float32.(vec(permutedims(p, (1, 2, 4, 3))))
        wf = Float32.(vec(permutedims(w, (1, 2, 4, 3))))
        sf = UInt32.(vec(starved))
        gpu = try
            stage2_gpu(pf, wf, sf, bm.C, bm.F1, bm.F2, cand, Ltab,
                       (nu, nv, V), nb; maxiter = 40, atol = 1e-11, refine = refine)
        catch e
            @warn "GPU stage failed — CPU fallback" exception = e
            nothing
        end
    else
        @info "XenaGPU: $why — using CPU path"
    end
    mode = gpu === nothing ? "CPU (threaded)" : "GPU: $(gpu.device)"
    if gpu !== nothing
        B1, B2, residual = gpu.B1, gpu.B2, gpu.residual
    end
    t_compute = time() - t0

    if gpu === nothing
        t0 = time()
        out = LinearIntegrals.decompose_views(p, w, starved, bm.A, bm.C, bm.F1, bm.F2;
                                               refine = refine, maxiter = 40, atol = 1e-11)
        B1, B2, residual = Float32.(out.B1), Float32.(out.B2), Float32.(out.residual)
        t_compute = time() - t0
        global _cpu_out = out
    end

    println("mode: ", mode)
    println("compute time: ", round(t_compute; digits = 2), " s")
    v1 = filter(isfinite, vec(B1)); v2 = filter(isfinite, vec(B2))
    if isempty(v1)
        println("B1: NO finite rays (all starved) — increase MC statistics")
    else
        println("B1 (photoelectric): finite rays = ", length(v1), "  range = [",
                round(minimum(v1); digits = 3), ", ", round(maximum(v1); digits = 3), "]")
        println("B2 (Compton):         range = [",
                round(minimum(v2); digits = 3), ", ", round(maximum(v2); digits = 3), "]")
    end
    vr = filter(isfinite, vec(residual))
    rms = isempty(vr) ? NaN : sqrt(sum(abs2, vr) / length(vr))
    rf = vec(residual); msk = isfinite.(rf)
    wm = vec(w)[msk]; rr = rf[msk]
    wrms = isempty(wm) ? NaN : sqrt(sum(wm.^2 .* rr.^2) / sum(wm.^2))
    println("model residual RMS (raw): ", round(rms; digits = 4),
            "   weighted (fitted bins only): ", round(wrms; digits = 6))

    if check && gpu !== nothing
        out = LinearIntegrals.decompose_views(p, w, starved, bm.A, bm.C, bm.F1, bm.F2;
                                              refine = refine, maxiter = 40, atol = 1e-11)
        m1 = isfinite.(B1) .& isfinite.(out.B1)
        m2 = isfinite.(B2) .& isfinite.(out.B2)
        d1 = isempty(m1) || !any(m1) ? 0.0 :
             maximum(abs.(Float64.(B1)[m1] .- out.B1[m1]))
        d2 = isempty(m2) || !any(m2) ? 0.0 :
             maximum(abs.(Float64.(B2)[m2] .- out.B2[m2]))
        println("cross-check max|b_gpu - b_cpu|: b1 = ", round(d1; digits = 6),
                "  b2 = ", round(d2; digits = 6))
    end

    XenaDat.save_npy(joinpath(analyzed, "B1.npy"), Float32.(B1))
    XenaDat.save_npy(joinpath(analyzed, "B2.npy"), Float32.(B2))
    XenaDat.save_npy(joinpath(analyzed, "p_eff.npy"), Float32.(B1 .+ B2))
    XenaDat.save_npy(joinpath(analyzed, "residual.npy"), Float32.(residual))
    open(joinpath(analyzed, "stage2_report.txt"), "w") do io
        println(io, "XENA stage-2 report (spectral basis decomposition)")
        println(io, "dat_dir: ", dat_dir)
        println(io, "spectrum: ", spec_path)
        println(io, "mode: ", mode)
        println(io, "Eref_keV: ", Eref, "  bin_edges_keV: ", edges)
        println(io, "A: ", bm.A, "  condA: ", bm.condA)
        println(io, "views: ", V, "  rays: ", nu * nv * V,
                "  excluded (starved): ", count(starved))
        println(io, "t_compute_s: ", round(t_compute; digits = 2))
        println(io, "residual_rms_raw: ", rms, "  residual_rms_weighted: ", wrms)
        if gpu === nothing && @isdefined(_cpu_out)
            println(io, "nonconverged: ", count(_cpu_out.nonconverged))
            println(io, "nnls_clamped: ", count(_cpu_out.clamped))
        end
    end
    println("outputs -> ", analyzed, "  (B1.npy, B2.npy, p_eff.npy, residual.npy, stage2_report.txt)")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
