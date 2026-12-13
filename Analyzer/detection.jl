include(joinpath(@__DIR__, "flat_dark_correction.jl"))

const _NPY_RD = Dict("<f4" => Float32, "<f8" => Float64, "|b1" => Bool,
                     "<u4" => UInt32, "<i4" => Int32)

function load_npy(path::AbstractString)
    io = open(path, "r")
    magic = read(io, 6)
    magic == UInt8[0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59] || error("\$path: not .npy")
    skip(io, 2)
    hlen = read(io, UInt16)
    hdr = String(read(io, Int(hlen)))
    m = match(r"'descr'\s*:\s*'([^']*)'", hdr)
    dt = m.captures[1]
    haskey(_NPY_RD, dt) || error("\$path: unsupported dtype '\$dt'")
    T = _NPY_RD[dt]
    m = match(r"'fortran_order'\s*:\s*(\w+)", hdr)
    fortran = m === nothing ? false : m.captures[1] == "True"
    m = match(r"'shape'\s*:\s*\(([^)]*)\)", hdr)
    shape = m === nothing ? () :
            tuple([parse(Int, x) for x in split(m.captures[1], ",") if !isempty(strip(x))]...)
    A = Array{T}(undef, shape...)
    read!(io, A)
    close(io)
    return A
end

module XenaDetect

using LinearAlgebra: dot
import Random
import ..XenaDat
using Main: load_npy

export neyman_pearson, r_value, classify_from_r, lambda_map, detect_scan


function neyman_pearson(y::AbstractArray{<:Integer}, y0::AbstractArray{<:Real};
                         eps::Float64=0.5)
    yv = Float64.(vec(y))
    y0v = max.(Float64.(vec(y0)), eps)
    valid = (y0v .> eps) .& (yv .> 0)
    if !any(valid)
        return (0.0, 0)
    end
    y_v = yv[valid]
    y0_v = y0v[valid]
    llr = sum(y_v .* log.(max.(y_v, 1e-10) ./ y0_v) .- (y_v .- y0_v))
    sigma = sqrt(max(sum(y0_v), 1.0))
    return (llr / sigma, sum(valid))
end

function r_value(y::AbstractArray, bin_low::Int, bin_high::Int,
                 flat_low::Real, flat_high::Real)
    y_lo = sum(Float64.(y[:, :, :, bin_low]))
    y_hi = sum(Float64.(y[:, :, :, bin_high]))
    if y_lo < 1 || y_hi < 1
        return (NaN, 0.0)
    end
    R = log(y_lo / y_hi) - log(flat_low / flat_high)
    snr = abs(R) / sqrt(1.0 / y_lo + 1.0 / y_hi)
    return (R, snr)
end

function classify_from_r(R; th=nothing, bin_edges_kev=[500, 1500, 3000, 5000, 9000])
    isnan(R) && return "unknown"
    if th !== nothing
        return R < th[1] ? "organic" : R < th[2] ? "light_metal" : "dense_metal"
    end
    is_mev = !isempty(bin_edges_kev) && bin_edges_kev[end] > 500.0
    if is_mev
        R < -0.45 ? "organic" :
        R < -0.15 ? "light_metal" : "dense_metal"
    else
        R < 0.02 ? "organic" :
        R < 0.15 ? "light_metal" : "dense_metal"
    end
end


function lambda_map(y::Array{<:Integer,4}, y0::Array{<:Real,4};
                     eps::Float64=0.5)
    V, nu, nv, nb = size(y)
    lam = zeros(Float64, nu, nv)
    Threads.@threads for idx in 1:(nu * nv)
        u = (idx - 1) % nu + 1
        v = (idx - 1) ÷ nu + 1
        y_px = vec(y[:, u, v, :])
        y0_px = vec(y0[:, u, v, :])
        lam[u, v] = neyman_pearson(y_px, y0_px; eps)[1]
    end
    return lam
end


function lambda_map_gpu(y::Array{UInt32,4}, y0::Array{Float32,4};
                         eps::Float64=0.5)
    V, nu, nv, nb = size(y)
    npx = nu * nv

    ctx = try
        XenaGPU.VkCtx()
    catch
        return nothing
    end
    @info "XenaGPU: Lambda map on $(ctx.device_name)"

    return nothing
end


function detect_scan(dat_dir::AbstractString;
                      bin_low::Int=1, bin_high::Int=3,
                      roi_size::Int=10, eps::Float64=0.5)
    files = sort(filter(x -> occursin(r"^view_\d+\.dat$", basename(x)),
                        readdir(dat_dir; join=true)))
    isempty(files) && error("no view_*.dat in $dat_dir")
    flat_path = joinpath(dat_dir, "flat.dat")
    isfile(flat_path) || error("no flat.dat in $dat_dir")

    views = [XenaDat.load_dat(f) for f in files]
    flat = XenaDat.load_dat(flat_path)
    V = length(views)
    nu, nv, nb = Int(views[1].hdr.nu), Int(views[1].hdr.nv), Int(views[1].hdr.nb)

    y = zeros(UInt32, V, nu, nv, nb)
    for (vi, vw) in enumerate(views)
        y[vi, :, :, :] .= vw.counts_total
    end

    N_flat = Float64(flat.hdr.n_events)
    N_view = Float64(views[1].hdr.n_events)
    flat_counts = Float64.(flat.counts_total)
    flat_norm = flat_counts .* (N_view / N_flat)

    T_bin_path = joinpath(dat_dir, "T_bin.npy")
    if isfile(T_bin_path)
        Tb = load_npy(T_bin_path)
        y0 = zeros(Float64, V, nu, nv, nb)
        for vi in 1:V
            y0[vi, :, :, :] .= flat_norm .* Tb[vi, :, :, :]
        end
        println("H0 from CAD (T_bin): total=$(round(sum(y0); digits=0))")
    else
        y0 = zeros(Float64, V, nu, nv, nb)
        for vi in 1:V
            y0[vi, :, :, :] .= flat_norm
        end
        println("H0 from flat (empty container): total=$(round(sum(y0); digits=0))")
    end

    println("loaded $V views, $nu x $nv px, $nb bins")
    println("counts: total=$(sum(Int, y)), per view ~$(sum(Int, y[1,:,:,:]))")
    println("H0 (flat): total=$(round(sum(y0); digits=0))")

    Lambda, n_eff = neyman_pearson(y, y0; eps)
    sig = abs(Lambda) > 3
    println("\nGlobal Lambda = $(round(Lambda; digits=2))  (n_eff = $n_eff)")
    println("  -> $(sig ? "SIGNIFICANT deviation from H0" : "consistent with H0")")

    println("\nComputing per-pixel Lambda map (threaded)...")
    lam = lambda_map(y, y0; eps)

    flat_lam = vec(lam)
    top_idx = sortperm(flat_lam; rev=true)[1:min(10, length(flat_lam))]
    println("  top-10 anomalous pixels:")
    for (i, idx) in enumerate(top_idx)
        u = (idx - 1) % nu + 1
        v = (idx - 1) ÷ nu + 1
        println("    $(rpad(i, 2)): Lambda=$(rpad(round(flat_lam[idx]; digits=1), 6))  u=$u  v=$v")
    end

    println("\nDual-energy R-value (bin$bin_low vs bin$bin_high):")
    flat_lo = sum(flat_norm[:, :, bin_low])
    flat_hi = sum(flat_norm[:, :, bin_high])
    R_global, snr_R = r_value(y, bin_low, bin_high, flat_lo, flat_hi)
    println("  global: R = $(round(R_global; digits=4))  (SNR = $(round(snr_R; digits=1)))")
    println("  classification: $(classify_from_r(R_global))")

    println("\n  Residual R-value (spectral signature of deviation from CAD):")
    resid_lo = sum(Int, y[:, :, :, bin_low]) - sum(y0[:, :, :, bin_low])
    resid_hi = sum(Int, y[:, :, :, bin_high]) - sum(y0[:, :, :, bin_high])
    T_res_lo = sum(Int, y[:, :, :, bin_low]) / max(sum(y0[:, :, :, bin_low]), 1)
    T_res_hi = sum(Int, y[:, :, :, bin_high]) / max(sum(y0[:, :, :, bin_high]), 1)
    R_resid = log(T_res_lo / T_res_hi)
    println("    transmission ratio (bin$(bin_low-1)/bin$(bin_high-1)): ",
            round(T_res_lo; digits=3), " / ", round(T_res_hi; digits=3))
    println("    residual R = ", round(R_resid; digits=4))
    println("    residual counts: lo=", resid_lo, "  hi=", resid_hi)
    if resid_lo < 0 && resid_hi < 0
        println("    -> ADDITIONAL attenuation detected (potential anomaly)")
        println("    -> residual material: ", classify_from_r(R_resid))
    elseif resid_lo > 0 && resid_hi > 0
        println("    -> LESS attenuation than model (GT bias, not anomaly)")
        println("    -> residual material: ", classify_from_r(R_resid))
    else
        println("    -> mixed residual (inconclusive)")
    end

    println("\n  Known material contributions (from CAD):")
    println("    steel walls:  2 x 50mm Fe, dominates total attenuation")
    println("    wood tables:  ~30cm C, small contribution")
    println("    Cu cage:      1mm Cu shell, localized")
    println("    electronics:  ~15cm Si/Cu mix, localized")
    println("    -> global R is dominated by steel walls (known)")
    println("    -> residual R isolates any UNEXPECTED material")

    if !isempty(top_idx)
        idx = top_idx[1]
        u_top = (idx - 1) % nu + 1
        v_top = (idx - 1) ÷ nu + 1
        u0 = max(1, u_top - roi_size ÷ 2)
        u1 = min(nu, u0 + roi_size)
        v0 = max(1, v_top - roi_size ÷ 2)
        v1 = min(nv, v0 + roi_size)
        y_roi = y[:, u0:u1, v0:v1, :]
        R_roi, snr_roi = r_value(y_roi, bin_low, bin_high, flat_lo, flat_hi)
        println("  ROI ($roi_size px around u=$u_top, v=$v_top):")
        println("    R = $(round(R_roi; digits=4))  (SNR = $(round(snr_roi; digits=1)))")
        println("    classification: $(classify_from_r(R_roi))")
    end

    println("\nPer-bin statistics:")
    for b in 1:nb
        y_b = sum(Int, y[:, :, :, b])
        y0_b = round(sum(y0[:, :, :, b]); digits=0)
        ratio = y_b / max(y0_b, 1)
        println("  bin $(b-1): measured=$y_b  expected=$y0_b  ratio=$(round(ratio; digits=3))")
    end

    out_dir = joinpath(dat_dir, "analyzed", "detection")
    mkpath(out_dir)
    XenaDat.save_npy(joinpath(out_dir, "lambda_map.npy"), Float32.(lam))

    report = Dict(
        "lambda_global" => Lambda,
        "n_effective" => n_eff,
        "significant" => sig,
        "r_value_global" => R_global,
        "r_value_snr" => snr_R,
        "classification_global" => classify_from_r(R_global),
        "counts_total" => sum(Int, y),
        "expected_total" => sum(y0),
        "bins" => Dict("low" => bin_low - 1, "high" => bin_high - 1),
    )
    if !isempty(top_idx)
        report["top_anomaly_lambda"] = flat_lam[top_idx[1]]
        report["top_anomaly_uv"] = [u_top, v_top]
        report["r_value_roi"] = R_roi
        report["classification_roi"] = classify_from_r(R_roi)
    end

    open(joinpath(out_dir, "detection_report.txt"), "w") do io
        println(io, "XENA detection report (projection domain)")
        for (k, v) in sort(collect(pairs(report)); by=first)
            println(io, "  $k: $v")
        end
    end

    println("\n-> $out_dir/")
    println("  lambda_map.npy, detection_report.txt")

    return (Lambda=Lambda, n_eff=n_eff, significant=sig,
            R=R_global, R_snr=snr_R, classification=classify_from_r(R_global),
            lambda_map=lam, report=report)
end

end


using .XenaDetect
using .XenaDat

function main(args::Vector{String})
    dat_dir = "../out_container_800m_prod"
    bin_low = 2
    bin_high = 4
    roi_size = 10
    out = ""
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--bin-low" && i < length(args); bin_low = parse(Int, args[i+1]); i += 1
        elseif a == "--bin-high" && i < length(args); bin_high = parse(Int, args[i+1]); i += 1
        elseif a == "--roi" && i < length(args); roi_size = parse(Int, args[i+1]); i += 1
        elseif a == "--out" && i < length(args); out = args[i+1]; i += 1
        elseif !startswith(a, "--"); dat_dir = a
        end
        i += 1
    end

    println("=" ^ 60)
    println("XENA DETECTION (projection domain, no reconstruction)")
    println("=" ^ 60)

    XenaDetect.detect_scan(dat_dir; bin_low=bin_low, bin_high=bin_high,
                            roi_size=roi_size)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
