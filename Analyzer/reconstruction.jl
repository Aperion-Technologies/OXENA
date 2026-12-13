include(joinpath(@__DIR__, "linear_integrals.jl"))

module XenaRecon

using LinearAlgebra: dot, axpy!
using Random

export ReconGeom, make_geom, fwd2d!, bwd2d!, adjoint_test, phantom2d,
       mlem!, osem!, fista_tv!, fbp!, zernike_modes, zernike_recon,
       tv_huber_grad!, mlem_variance, rmse

struct ReconGeom
    N::Int; U::Int; V::Int; S::Int
    delta::Float64
    ds::Float64
    angles::Vector{Float64}
end

function make_geom(hdrs::Vector{<:Any}; N::Int=256, delta::Real=0.0,
                   S::Int=1, angles::Vector{Float64}=Float64[])
    hdr = hdrs[1]
    mag = hdr.sdd_mm / hdr.sod_mm
    ds = hdr.pitch_mm / mag
    U = Int(hdr.nu)
    V = length(hdrs)
    isempty(angles) && (angles = [-deg2rad(Float64(h.theta_deg)) for h in hdrs])
    return ReconGeom(N, U, V, S, Float64(delta), ds, angles)
end


function fwd2d_cpu!(y::Vector{Float32}, x::Vector{Float32},
                    angles::Vector{Float64}, vmask::Vector{UInt32},
                    N::Int, U::Int, V::Int, S::Int, delta::Float64, ds::Float64)
    ntot = V * U * S
    Threads.@threads for id in 0:(ntot-1)
        is = id % S
        ray = id ÷ S
        iu = ray % U
        iv = ray ÷ U
        if vmask[iv + 1] == 0
            y[id + 1] = 0.0f0
            continue
        end
        phi = angles[iv + 1]
        dx, dy = cos(phi), sin(phi)
        nx, ny = -dy, dx
        s = (iu - 0.5 * (U - 1)) * ds
        halfN = 0.5 * (N - 1)
        L = delta * (0.5 * N * (abs(dx) + abs(dy)) + 1.0)
        ns = ceil(Int, 2.0 * L / delta) + 1
        acc = 0.0
        @inbounds for k in 0:(ns-1)
            t = -L + k * delta
            px, py = t * dx + s * nx, t * dy + s * ny
            fx, fy = px / delta + halfN, py / delta + halfN
            ax, ay = floor(Int, fx), floor(Int, fy)
            (ax < -1 || ax > N || ay < -1 || ay > N) && continue
            wx, wy = fx - ax, fy - ay
            for o1 in 0:1, o2 in 0:1
                X, Y = ax + o1, ay + o2
                (X < 0 || X >= N || Y < 0 || Y >= N) && continue
                w = (o1 == 0 ? 1 - wx : wx) * (o2 == 0 ? 1 - wy : wy)
                acc += delta * w * x[is + 1 + S * (X + N * Y)]
            end
        end
        y[id + 1] = acc
    end
    return y
end

function bwd2d_cpu!(o::Vector{Float32}, y::Vector{Float32},
                    angles::Vector{Float64}, vmask::Vector{UInt32},
                    N::Int, U::Int, V::Int, S::Int, delta::Float64, ds::Float64)
    ntot = N * N * S
    Threads.@threads for id in 0:(ntot-1)
        is = id % S
        vox = id ÷ S
        a = vox % N
        b = vox ÷ N
        halfN = 0.5 * (N - 1)
        vx, vy = (a - halfN) * delta, (b - halfN) * delta
        acc = 0.0
        @inbounds for iv in 0:(V-1)
            vmask[iv + 1] == 0 && continue
            phi = angles[iv + 1]
            dx, dy = cos(phi), sin(phi)
            nx, ny = -dy, dx
            sv = vx * nx + vy * ny
            fu = sv / ds + 0.5 * (U - 1)
            u0 = floor(Int, fu)
            wu = fu - u0
            g = 0.0
            if 0 <= u0 < U
                g += (1 - wu) * y[is + 1 + S * (u0 + U * iv)]
            end
            if 0 <= u0 + 1 < U
                g += wu * y[is + 1 + S * (u0 + 1 + U * iv)]
            end
            acc += delta * g
        end
        o[id + 1] = acc
    end
    return o
end

fwd2d!(y, x, g::ReconGeom, vmask; gpu=nothing) =
    gpu === nothing ? fwd2d_cpu!(y, x, g.angles, vmask, g.N, g.U, g.V, g.S, g.delta, g.ds) :
                      gpu.fwd!(y, x, vmask)
bwd2d!(o, y, g::ReconGeom, vmask; gpu=nothing) =
    gpu === nothing ? bwd2d_cpu!(o, y, g.angles, vmask, g.N, g.U, g.V, g.S, g.delta, g.ds) :
                      gpu.bwd!(o, y, vmask)

function adjoint_test(g::ReconGeom; gpu=nothing, seed::Int=1)
    rng = Random.MersenneTwister(seed)
    x = rand(rng, Float32, g.S * g.N^2)
    y = rand(rng, Float32, g.S * g.U * g.V)
    vmask = fill(UInt32(1), g.V)
    Ax = similar(y); By = similar(x)
    fwd2d!(Ax, x, g, vmask; gpu)
    bwd2d!(By, y, g, vmask; gpu)
    return (dot_test = abs(dot(Ax, y) - dot(x, By)) / max(abs(dot(Ax, y)), 1e-30),
            scale = dot(Ax, y) / dot(x, By))
end

function phantom2d(N::Int, delta::Float64)
    x = zeros(Float32, N * N)
    halfN = 0.5 * (N - 1)
    R = 0.45 * N * delta
    wall = 5.0
    mu_wall = 0.030
    mu_wood = 0.0016
    mu_cu = 0.010
    @inbounds for b in 0:(N-1), a in 0:(N-1)
        vx, vy = (a - halfN) * delta, (b - halfN) * delta
        r = hypot(vx, vy)
        v = 0.0f0
        if R - wall <= r <= R
            v = mu_wall
        elseif r < R - wall
            if abs(vy) < 0.18R && (abs(vx - 0.45R) < 0.16R || abs(vx + 0.45R) < 0.16R)
                v = mu_wood
            end
            if abs(vx - 0.45R) < 0.06R && abs(vy) < 0.05R
                v = mu_cu
            end
        end
        x[a + N * b + 1] = v
    end
    return x
end

rmse(x, ref) = sqrt(sum(abs2, Float64.(x) .- Float64.(ref)) / length(ref))

function _ramlak(ds::Float64, n::Int)
    h = zeros(Float64, 2n + 1)
    for k in -n:n
        if k == 0
            h[n + 1] = 1 / (4 * ds^2)
        elseif isodd(k)
            h[n + k + 1] = -1 / (pi^2 * k^2 * ds^2)
        end
    end
    return h
end

function fbp!(x::Vector{Float32}, y::Vector{Float32}, g::ReconGeom; gpu=nothing)
    N, U, V, S = g.N, g.U, g.V, g.S
    ds, delta = g.ds, g.delta
    h = _ramlak(ds, U)
    yf = similar(y)
    Threads.@threads for idx in 0:(V * S - 1)
        iv = idx ÷ S
        is = idx % S
        for n in 0:(U-1)
            acc = 0.0
            @inbounds for m in 0:(U-1)
                ym = y[is + 1 + S * (m + U * iv)]
                ym == 0 && continue
                acc += h[n - m + U + 1] * ym
            end
            yf[is + 1 + S * (n + U * iv)] = ds * acc
        end
    end
    vmask = fill(UInt32(1), V)
    bwd2d!(x, yf, g, vmask; gpu)
    x .*= Float32(pi / V / delta)
    return x
end

function mlem!(x::Vector{Float32}, yval::Vector{Float32}, ymask::Vector{Float32},
               g::ReconGeom; iters::Int=50, gpu=nothing, eps::Float32=1f-6)
    vmask = fill(UInt32(1), g.V)
    sens = zeros(Float32, length(x))
    bwd2d!(sens, ymask, g, vmask; gpu)
    yh = similar(yval)
    num = similar(x)
    rmax = Float32(100.0)
    xmax = Float32(10.0 * maximum(yval) / g.delta)
    for _ in 1:iters
        fwd2d!(yh, x, g, vmask; gpu)
        @inbounds yh .= min.(yval ./ max.(yh, eps), rmax)
        bwd2d!(num, yh, g, vmask; gpu)
        @inbounds x .= x .* (num .+ eps) ./ (sens .+ eps)
        clamp!(x, 0.0f0, xmax)
    end
    return x
end

function osem!(x::Vector{Float32}, yval::Vector{Float32}, ymask::Vector{Float32},
               g::ReconGeom; iters::Int=20, nsub::Int=6, gpu=nothing,
               eps::Float32=1f-6)
    V = g.V
    nsub = min(nsub, V)
    subs = [UInt32.([(iv - 1) % nsub == k - 1 for iv in 1:V]) for k in 1:nsub]
    rmask = [Float32[] for _ in 1:nsub]
    sens = [similar(x) for _ in 1:nsub]
    yh = similar(yval)
    num = similar(x)
    for k in 1:nsub
        rm = similar(ymask)
        for idx in 0:(g.S * g.U * V - 1)
            is = idx % g.S
            ray = idx ÷ g.S
            iv = ray ÷ g.U
            rm[idx + 1] = subs[k][iv + 1] == 1 ? ymask[idx + 1] : 0.0f0
        end
        rmask[k] = rm
        bwd2d!(sens[k], rm, g, subs[k]; gpu)
    end
    rmax = Float32(100.0)
    xmax = Float32(10.0 * maximum(yval) / g.delta)
    for _ in 1:iters, k in 1:nsub
        fwd2d!(yh, x, g, subs[k]; gpu)
        @inbounds yh .= min.(yval .* rmask[k] ./ max.(yh, eps), rmax)
        bwd2d!(num, yh, g, subs[k]; gpu)
        @inbounds x .= x .* (num .+ eps) ./ (sens[k] .+ eps)
        clamp!(x, 0.0f0, xmax)
    end
    return x
end

function tv_huber_grad!(grad::Vector{Float32}, x::Vector{Float32},
                        N::Int, S::Int, lambda::Float64, epsH::Float64)
    ntot = N * N * S
    fill!(grad, 0.0f0)
    @inbounds Threads.@threads for id in 0:(ntot-1)
        is = id % S
        vox = id ÷ S
        a = vox % N
        b = vox ÷ N
        c = x[id + 1]
        g = 0.0
        if a + 1 < N
            t = (x[is + 1 + S * (a + 1 + N * b)] - c)
            g += t / sqrt(t * t + epsH * epsH)
        end
        if a > 0
            t = (c - x[is + 1 + S * (a - 1 + N * b)])
            g -= t / sqrt(t * t + epsH * epsH)
        end
        if b + 1 < N
            t = (x[is + 1 + S * (a + N * (b + 1))] - c)
            g += t / sqrt(t * t + epsH * epsH)
        end
        if b > 0
            t = (c - x[is + 1 + S * (a + N * (b - 1))])
            g -= t / sqrt(t * t + epsH * epsH)
        end
        grad[id + 1] = lambda * g
    end
    return grad
end

function fista_tv!(x::Vector{Float32}, yval::Vector{Float32},
                   w::Vector{Float32}, g::ReconGeom; iters::Int=60,
                   lambda::Real=0.1, gpu=nothing)
    vmask = fill(UInt32(1), g.V)
    N, S = g.N, g.S
    epsH = 1e-3
    v = ones(Float32, length(x))
    Ld = 1.0
    for _ in 1:3
        nrm = maximum(abs.(v))
        nrm > 0 && (v ./= nrm)
        yv = similar(yval)
        fwd2d!(yv, v, g, vmask; gpu)
        yv .= w .* yv
        bwd2d!(v, yv, g, vmask; gpu)
        Ld = maximum(abs.(v))
    end
    Ld = max(Ld, 1e-6)
    L = Ld + 8.0 * Float64(lambda) / epsH
    step = Float32(1.0 / L)

    z = copy(x); xprev = copy(x)
    Ax = similar(yval); r = similar(yval)
    grad = similar(x); tvgrad = similar(x)
    for it in 1:iters
        fwd2d!(Ax, z, g, vmask; gpu)
        @inbounds r .= w .* (Ax .- yval)
        bwd2d!(grad, r, g, vmask; gpu)
        tv_huber_grad!(tvgrad, z, N, S, Float64(lambda), epsH)
        @inbounds x .= max.(z .- step .* (grad .+ tvgrad), 0.0f0)
        beta = Float32(it / (it + 3))
        @inbounds z .= x .+ beta .* (x .- xprev)
        xprev .= x
    end
    return x
end

function mlem_variance(x::Vector{Float32}, w::Vector{Float32},
                       g::ReconGeom; gpu=nothing)
    vmask = fill(UInt32(1), g.V)
    bw = zeros(Float32, length(x))
    bwd2d!(bw, w, g, vmask; gpu)
    return @. x / max(bw, 1f-6)
end

function zernike_radial(n::Int, m::Int, rho::Float64)
    val = 0.0
    for k in 0:((n - m) ÷ 2)
        val += (-1.0)^k * factorial(big(n - k)) /
               (factorial(big(k)) * factorial(big((n + m) ÷ 2 - k)) *
                factorial(big((n - m) ÷ 2 - k))) * rho^(n - 2k)
    end
    return val
end

function zernike_modes(g::ReconGeom)
    N, delta, S = g.N, g.delta, max(g.S, 1)
    halfN = 0.5 * (N - 1)
    R = 0.98 * 0.5 * N * delta
    modes = Vector{Vector{Float32}}()
    names = String[]
    for n in 0:2:4, m in 0:n
        (n - m) % 2 == 0 || continue
        if m == 0
            img = zeros(Float32, N * N * S)
            for b in 0:(N-1), a in 0:(N-1)
                vx, vy = (a - halfN) * delta, (b - halfN) * delta
                rho = hypot(vx, vy) / R
                if rho <= 1
                    img[a + N * b + 1] = zernike_radial(n, 0, rho)
                end
            end
            push!(modes, img); push!(names, "Z($(n),0)")
        else
            for sgn in (0, 1)
                img = zeros(Float32, N * N * S)
                for b in 0:(N-1), a in 0:(N-1)
                    vx, vy = (a - halfN) * delta, (b - halfN) * delta
                    rho = hypot(vx, vy) / R
                    if rho <= 1
                        th = atan(vy, vx)
                        v = zernike_radial(n, m, rho)
                        img[a + N * b + 1] = sgn == 0 ? v * cos(m * th) : v * sin(m * th)
                    end
                end
                push!(modes, img); push!(names, "Z($(n),$(m))$(sgn == 0 ? "c" : "s")")
            end
        end
    end
    return modes, names
end

function zernike_recon(yval::Vector{Float32}, w::Vector{Float32},
                       modes::Vector{Vector{Float32}}, g::ReconGeom; gpu=nothing)
    vmask = fill(UInt32(1), g.V)
    K = length(modes)
    Phi = [similar(yval) for _ in 1:K]
    for k in 1:K
        fwd2d!(Phi[k], modes[k], g, vmask; gpu)
    end
    M = zeros(Float64, K, K)
    b = zeros(Float64, K)
    for k in 1:K, l in 1:K
        M[k, l] = dot(Float64.(w .* Phi[k]), Float64.(Phi[l]))
    end
    for k in 1:K
        b[k] = dot(Float64.(w .* Phi[k]), Float64.(yval))
    end
    c = try
        M \ b
    catch
        pinv(M) * b
    end
    x = zeros(Float32, length(modes[1]))
    for k in 1:K
        axpy!(Float32(c[k]), modes[k], x)
    end
    cov = try
        inv(M)
    catch
        zeros(K, K)
    end
    return x, c, cov
end

end

using Random

include_dependency(joinpath(@__DIR__, "shaders", "xena_fwd2d.spv"))
include_dependency(joinpath(@__DIR__, "shaders", "xena_bwd2d.spv"))

mutable struct GpuProj
    ctx
    kF; kB
    bX; bY; bO; bAng; bVm
    N::Int; U::Int; V::Int; S::Int
    delta::Float64; ds::Float64
end

function GpuProj(g::XenaRecon.ReconGeom)
    ctx = XenaGPU.VkCtx()
    kF = XenaGPU.Kernel(ctx, joinpath(@__DIR__, "shaders", "xena_fwd2d.spv"), 4, 48)
    kB = XenaGPU.Kernel(ctx, joinpath(@__DIR__, "shaders", "xena_bwd2d.spv"), 4, 48)
    nx = g.S * g.N^2
    ny = g.S * g.U * g.V
    bX  = XenaGPU.GpuBuf(ctx, 4nx)
    bY  = XenaGPU.GpuBuf(ctx, 4ny)
    bO  = XenaGPU.GpuBuf(ctx, 4nx)
    bAng = XenaGPU.GpuBuf(ctx, 4g.V)
    bVm  = XenaGPU.GpuBuf(ctx, 4g.V)
    ang = Float32.(g.angles)
    XenaGPU.upload!(bAng, ang)
    return GpuProj(ctx, kF, kB, bX, bY, bO, bAng, bVm,
                   g.N, g.U, g.V, g.S, g.delta, g.ds)
end

function gpu_fwd!(p::GpuProj, y::Vector{Float32}, x::Vector{Float32},
                  vmask::Vector{UInt32})
    XenaGPU.upload!(p.bX, x)
    XenaGPU.upload!(p.bVm, vmask)
    XenaGPU.bind!(p.ctx, p.kF, [p.bX, p.bY, p.bAng, p.bVm])
    pc = UInt32[p.N, p.U, p.V, p.S, p.V * p.U * p.S, 0, 0, 0,
                Float32(p.delta), Float32(p.ds), 0, 0]
    XenaGPU.dispatch!(p.ctx, p.kF, p.V * p.U * p.S,
                      Vector{UInt8}(reinterpret(UInt8, pc)))
    copyto!(y, unsafe_wrap(Vector{Float32}, Ptr{Float32}(p.bY.ptr),
                           length(y)))
    return y
end

function gpu_bwd!(p::GpuProj, o::Vector{Float32}, g::Vector{Float32},
                  vmask::Vector{UInt32})
    XenaGPU.upload!(p.bY, g)
    XenaGPU.upload!(p.bVm, vmask)
    XenaGPU.bind!(p.ctx, p.kB, [p.bY, p.bAng, p.bVm, p.bO])
    pc = UInt32[p.N, p.U, p.V, p.S, p.N * p.N * p.S, 0, 0, 0,
                Float32(p.delta), Float32(p.ds), 0, 0]
    XenaGPU.dispatch!(p.ctx, p.kB, p.N * p.N * p.S,
                      Vector{UInt8}(reinterpret(UInt8, pc)))
    copyto!(o, unsafe_wrap(Vector{Float32}, Ptr{Float32}(p.bO.ptr),
                           length(o)))
    return o
end

function _poisson(rng::Random.AbstractRNG, lam::Float64)
    lam > 100.0 && begin
        g = sum(rand(rng) for _ in 1:12) - 6.0
        return max(0, round(Int, lam + sqrt(lam) * g))
    end
    L = exp(-lam); k = 0; p = 1.0
    while true
        p *= rand(rng)
        p > L ? (k += 1) : break
    end
    return k
end

function self_test(gpu::Union{Nothing,GpuProj})
    println("---- stage-3 self-test (phantom) ----")
    N = 128; delta = 25.0; S = 1
    U = 64; ds = 25.0
    angles = collect(range(0.0, 2pi; length = 24))
    g = XenaRecon.ReconGeom(N, U, 24, S, delta, ds, angles)
    at = XenaRecon.adjoint_test(g; gpu)
    println("adjoint dot test: |<Ax,y>-<x,By>|/<Ax,y> = ",
            round(at.dot_test; digits = 4), "   scale <Ax,y>/<x,By> = ",
            round(at.scale; digits = 4))
    ref = XenaRecon.phantom2d(N, delta)
    ytrue = zeros(Float32, U * 24 * S)
    vmask = fill(UInt32(1), 24)
    XenaRecon.fwd2d!(ytrue, ref, g, vmask; gpu)
    rng = MersenneTwister(7)
    nphot = 1f5
    wgt = zeros(Float32, length(ytrue))
    yobs = similar(ytrue)
    for i in eachindex(ytrue)
        att = exp(-Float64(ytrue[i]))
        cnt = _poisson(rng, nphot * att)
        yobs[i] = cnt > 0 ? -log(cnt / nphot) : 0.0f0
        wgt[i] = cnt
    end
    ymask = Float32.(wgt .> 0)
    yval = yobs .* ymask
    println("phantom: ", Int(sum(ymask)), "/", length(ymask), " rays with counts; RMSE ref = ",
            round(XenaRecon.rmse(ref, ref); digits = 6))
    for (name, solve) in [
        ("FBP    ", () -> begin
            x = zeros(Float32, N * N * S)
            XenaRecon.fbp!(x, yval, g; gpu)
            x
        end),
        ("MLEM   ", () -> begin
            x = fill(Float32(maximum(ref) / 4), N * N * S)
            XenaRecon.mlem!(x, yval, ymask, g; iters = 40, gpu)
            x
        end),
        ("OSEM   ", () -> begin
            x = fill(Float32(maximum(ref) / 4), N * N * S)
            XenaRecon.osem!(x, yval, ymask, g; iters = 8, nsub = 6, gpu)
            x
        end),
        ("FISTA-TV", () -> begin
            x = zeros(Float32, N * N * S)
            XenaRecon.fista_tv!(x, yval, wgt, g; iters = 60, lambda = 3e-4, gpu)
            x
        end),
        ("ZERNIKE", () -> begin
            modes, _ = XenaRecon.zernike_modes(g)
            x, c, _ = XenaRecon.zernike_recon(yval, wgt, modes, g; gpu)
            x
        end)]
        x = solve()
        println(name, " RMSE = ", round(XenaRecon.rmse(x, ref); digits = 6))
    end
    println("---- self-test done ----")
end

using .XenaRecon
using .XenaDat
using .XenaGPU
using LinearAlgebra: dot

function main(args::Vector{String})
    dat_dir = "../out_container_800m_prod"
    solver = "mlem"; iters = 40; N = 256; voxel = 0.0
    slices = ""; lambda = 3e-4; nsub = 6; nviews = 0
    basis = "p_eff"; check = false; blur = false; outdir = ""
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--solver" && i < length(args); solver = args[i+1]; i += 1
        elseif a == "--iters" && i < length(args); iters = parse(Int, args[i+1]); i += 1
        elseif a == "--n" && i < length(args); N = parse(Int, args[i+1]); i += 1
        elseif a == "--voxel" && i < length(args); voxel = parse(Float64, args[i+1]); i += 1
        elseif a == "--slices" && i < length(args); slices = args[i+1]; i += 1
        elseif a == "--lambda" && i < length(args); lambda = parse(Float64, args[i+1]); i += 1
        elseif a == "--subset" && i < length(args); nsub = parse(Int, args[i+1]); i += 1
        elseif a == "--views" && i < length(args); nviews = parse(Int, args[i+1]); i += 1
        elseif a == "--basis" && i < length(args); basis = args[i+1]; i += 1
        elseif a == "--check"; check = true
        elseif a == "--blur-search"; blur = true
        elseif a == "--out" && i < length(args); outdir = args[i+1]; i += 1
        elseif !startswith(a, "--"); dat_dir = a
        end
        i += 1
    end
    println("== XENA stage-3: tomographic reconstruction ==")
    println("dat dir: ", dat_dir, "  solver: ", solver)

    analyzed = joinpath(dat_dir, "analyzed")
    isfile(joinpath(analyzed, "p_eff.npy")) ||
        error("run linear_integrals.jl (stage 2) first")
    pf = load_npy(joinpath(analyzed, "$(basis).npy"))
    starved = load_npy(joinpath(analyzed, "starved.npy"))
    flat_path = joinpath(dat_dir, "flat.dat")
    flatf = XenaDat.load_dat(flat_path)
    files = sort(filter(x -> occursin(r"^view_\d+\.dat$", basename(x)),
                        readdir(dat_dir; join=true)))
    frames = Vector{XenaDat.XenaFrame}(undef, length(files))
    Threads.@threads for j in eachindex(files)
        frames[j] = XenaDat.load_dat(files[j])
    end
    order = sortperm([Int(f.hdr.view_idx) for f in frames]); frames = frames[order]
    V = length(frames)
    nu, nv = Int(flatf.hdr.nu), Int(flatf.hdr.nv)
    counts = cat([f.counts_total for f in frames]...; dims = 4)

    valid_per_v = [count(.!starved[:, v, :]) for v in 1:nv]
    if isempty(slices)
        best = sortperm(valid_per_v; rev = true)[1:min(6, nv)]
        slice_list = sort(unique(best))
    else
        a, b = parse.(Int, split(slices, ":"))
        slice_list = collect(a:b)
    end
    S = length(slice_list)
    println("slices (v-rows): ", slice_list, "  valid rays per slice: ",
            [valid_per_v[v] for v in slice_list])

    mag = flatf.hdr.sdd_mm / flatf.hdr.sod_mm
    ds = flatf.hdr.pitch_mm / mag
    angles = [-deg2rad(Float64(f.hdr.theta_deg)) for f in frames]
    if nviews > 0 && nviews < V
        angles = angles[1:nviews]
        V = nviews
    end
    U = nu
    if voxel <= 0
        voxel = 2 * 3300.0 / N
    end
    g = XenaRecon.ReconGeom(N, U, V, S, voxel, ds, angles)
    println("grid: $N x $N @ $(round(voxel; digits=1)) mm, U=$U rays @ ds=$(round(ds; digits=2)) mm, V=$V views, S=$S slices")

    ny = V * U * S
    yval = zeros(Float32, ny); ymask = zeros(Float32, ny); wgt = zeros(Float32, ny)
    for (si, v) in enumerate(slice_list), iv in 1:V, iu in 1:U
        idx = (si - 1) + S * ((iu - 1) + U * (iv - 1)) + 1
        if !starved[iu, v, iv]
            pv = pf[iu, v, iv]
            if isfinite(pv)
                yval[idx] = pv
                ymask[idx] = 1.0f0
            end
        end
        wgt[idx] = sum(Int, counts[iu, v, :, iv])
    end
    println("valid rays: ", count(ymask .> 0), " / ", ny)

    XenaGPU.init_vulkan_env!()
    gpu = nothing
    devname = ""
    ok, why = XenaGPU.canary_ok()
    if ok
        gpu = try
            p = GpuProj(g)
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

    self_test(gpu)

    nx = N * N * S
    t0 = time()
    unc = nothing
    if solver == "fbp"
        x = zeros(Float32, nx)
        XenaRecon.fbp!(x, yval, g; gpu)
    elseif solver == "mlem"
        x = fill(0.05f0, nx)
        XenaRecon.mlem!(x, yval, ymask, g; iters = iters, gpu)
        unc = XenaRecon.mlem_variance(x, wgt, g; gpu)
    elseif solver == "osem"
        x = fill(0.05f0, nx)
        XenaRecon.osem!(x, yval, ymask, g; iters = iters, nsub = nsub, gpu)
        unc = XenaRecon.mlem_variance(x, wgt, g; gpu)
    elseif solver == "fista"
        x = zeros(Float32, nx)
        XenaRecon.fista_tv!(x, yval, wgt, g; iters = iters, lambda = lambda, gpu)
    elseif solver == "detection"
        println("Detection solver: use detection.jl directly")
        println("  julia --project=. detection.jl $(dat_dir)")
        x = zeros(Float32, 1)
        unc = nothing
    elseif solver == "zernike"
        modes, names = XenaRecon.zernike_modes(g)
        x, c, cov = XenaRecon.zernike_recon(yval, wgt, modes, g; gpu)
        unc = zeros(Float32, nx)
        for k in 1:length(modes), l in 1:length(modes)
            ck = cov[k, l]
            ck == 0 && continue
            @inbounds @. unc += ck * modes[k] * modes[l]
        end
        println("Zernike coefficients: ", round.(c; digits = 4))
    else
        error("unknown solver: $solver")
    end
    t_rec = time() - t0

    out = isempty(outdir) ? joinpath(analyzed, "recon") : outdir
    mkpath(out)
    XenaDat.save_npy(joinpath(out, "mu_$(basis).npy"),
                     permutedims(reshape(x, S, N, N), (2, 3, 1)))
    if unc !== nothing
        XenaDat.save_npy(joinpath(out, "uncertainty_$(basis).npy"),
                         permutedims(reshape(sqrt.(max.(unc, 0.0f0)), S, N, N), (2, 3, 1)))
    end
    vz = [(v - (nv - 1) / 2) * flatf.hdr.pitch_mm / mag for v in slice_list]
    XenaDat.save_npy(joinpath(out, "slice_z_mm.npy"), Float32.(vz))
    open(joinpath(out, "recon_report.txt"), "w") do io
        println(io, "XENA stage-3 reconstruction report")
        println(io, "dat_dir: ", dat_dir, "  solver: ", solver)
        println(io, "mode: ", gpu === nothing ? "CPU (threaded)" : "GPU: $(devname)")
        println(io, "grid: $N x $N @ $(round(voxel; digits=2)) mm  ds=$(round(ds; digits=2)) mm")
        println(io, "views: ", V, "  slices(v-rows): ", slice_list, "  z_mm: ",
                round.(vz; digits = 1))
        println(io, "valid rays: ", count(ymask .> 0), " / ", ny)
        println(io, "iters: ", iters, "  lambda: ", lambda)
        println(io, "t_recon_s: ", round(t_rec; digits = 2))
        println(io, "mu range: [", round(minimum(x); digits = 5), ", ",
                round(maximum(x); digits = 5), "]")
        println(io, "basis: ", basis, " (mu in 1/mm at Eref)")
    end
    println("mu range: [", round(minimum(x); digits = 5), ", ",
            round(maximum(x); digits = 5), "]  (1/mm)")
    println("outputs -> ", out)
    println("reconstruction time: ", round(t_rec; digits = 2), " s")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
