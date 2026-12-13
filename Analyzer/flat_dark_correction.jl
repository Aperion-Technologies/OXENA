module XenaDat

export XenaHeader, XenaFrame, load_dat, write_dat, check_consistency,
       line_integrals, scatter_truth, scatter_fraction, cat_maps,
       ideal_transmission, starvation_mask, poses_from_theta,
       stage1_view, stage1_dir, save_npy, DEFAULT_CAT_NAMES, expected_file_size

const MAGIC = "XENADAT1"

const DEFAULT_CAT_NAMES = ["primary", "scatter", "brems", "fluor", "other"]

struct XenaHeader
    version::Int32
    kind::Int32
    view_idx::Int32
    nb::Int32
    nu::Int32
    nv::Int32
    ncat::Int32
    energy_blur::Bool
    photon_counting::Bool
    theta_deg::Float64
    sdd_mm::Float64
    sod_mm::Float64
    pitch_mm::Float64
    thick_mm::Float64
    exposure_s::Float64
    spot_mm::Float64
    res_pct::Float64
    eref_kev::Float64
    n_events::UInt64
    bin_edges_kev::Vector{Float64}
end

struct XenaFrame
    hdr::XenaHeader
    counts_total::Array{UInt32,3}
    counts_cat::Array{UInt32,4}
    ideal_cat::Array{UInt32,4}
    edep_cat::Array{Float64,3}
end

expected_file_size(nb::Integer, nu::Integer, nv::Integer, ncat::Integer) =
    (124 + 8 * (nb + 1)) + 4 * (1 + 2 * ncat) * nb * nu * nv + 8 * ncat * nu * nv

function load_dat(path::AbstractString)
    ENDIAN_BOM == 0x04030201 || error("XenaDat.jl requires a little-endian host")
    bytes = read(path)
    io = IOBuffer(bytes)
    magic = String(read(io, 8))
    magic == MAGIC ||
        error("$(basename(path)): bad magic $(repr(magic)), expected $(repr(MAGIC))")
    version, kind, view_idx, nb, nu, nv, ncat, eblur, pcount =
        ntuple(_ -> read(io, Int32), 9)
    nb, nu, nv, ncat = Int(nb), Int(nu), Int(nv), Int(ncat)
    nb >= 1 && nu >= 1 && nv >= 1 && ncat >= 1 ||
        error("degenerate dims: nb=$nb nu=$nu nv=$nv ncat=$ncat")
    theta, sdd, sod, pitch, thick, expo, spot, respct, eref =
        ntuple(_ -> read(io, Float64), 9)
    n_events = read(io, UInt64)
    edges = [read(io, Float64) for _ in 1:(nb + 1)]

    need = expected_file_size(nb, nu, nv, ncat)
    length(bytes) == need || error("$(basename(path)): file size $(length(bytes)) != expected $need — writer bug or truncated file")

    tot = Array{UInt32,3}(undef, nv, nu, nb);      read!(io, tot)
    cat = Array{UInt32,4}(undef, nv, nu, nb, ncat); read!(io, cat)
    ide = Array{UInt32,4}(undef, nv, nu, nb, ncat); read!(io, ide)
    edp = Array{Float64,3}(undef, nv, nu, ncat);   read!(io, edp)
    @assert position(io) == length(bytes)

    hdr = XenaHeader(version, kind, view_idx, Int32(nb), Int32(nu), Int32(nv), Int32(ncat),
                     eblur != 0, pcount != 0,
                     theta, sdd, sod, pitch, thick, expo, spot, respct, eref,
                     n_events, edges)
    if pcount != 0 && iszero(ide)
        @warn "$(basename(path)): photonCounting=1 but idealCat is all zeros"
    end
    return XenaFrame(hdr,
                     permutedims(tot, (2, 1, 3)),
                     permutedims(cat, (2, 1, 3, 4)),
                     permutedims(ide, (2, 1, 3, 4)),
                     permutedims(edp, (2, 1, 3)))
end

function write_dat(path::AbstractString, hdr::XenaHeader,
                   counts_total::AbstractArray{UInt32,3},
                   counts_cat::AbstractArray{UInt32,4},
                   ideal_cat::AbstractArray{UInt32,4},
                   edep_cat::AbstractArray{Float64,3})
    nu, nv, nb = size(counts_total)
    ncat = size(counts_cat, 4)
    size(ideal_cat) == size(counts_cat) || error("ideal_cat must match counts_cat")
    size(edep_cat) == (nu, nv, ncat) || error("edep_cat must be [u,v,cat]")
    io = IOBuffer()
    write(io, MAGIC)
    for x in (Int32(hdr.version), Int32(hdr.kind), Int32(hdr.view_idx),
              Int32(nb), Int32(nu), Int32(nv), Int32(ncat),
              Int32(hdr.energy_blur), Int32(hdr.photon_counting))
        write(io, x)
    end
    for x in (hdr.theta_deg, hdr.sdd_mm, hdr.sod_mm, hdr.pitch_mm, hdr.thick_mm,
              hdr.exposure_s, hdr.spot_mm, hdr.res_pct, hdr.eref_kev)
        write(io, Float64(x))
    end
    write(io, UInt64(hdr.n_events))
    foreach(e -> write(io, Float64(e)), hdr.bin_edges_kev)
    write(io, permutedims(counts_total, (2, 1, 3)))
    write(io, permutedims(counts_cat,   (2, 1, 3, 4)))
    write(io, permutedims(ideal_cat,    (2, 1, 3, 4)))
    write(io, permutedims(edep_cat,     (2, 1, 3)))
    open(path, "w") do fh
        write(fh, take!(io))
    end
    return path
end

function check_consistency(f::XenaFrame)
    s = dropdims(sum(f.counts_cat; dims=4); dims=4)
    diff = Int64.(s) .- Int64.(f.counts_total)
    n_bad = count(!iszero, diff)
    max_abs = n_bad > 0 ? maximum(abs, diff) : 0
    return (mismatch_frac = n_bad / length(diff), n_bad = n_bad, max_abs = max_abs)
end

function cat_maps(f::XenaFrame; cat_names::Vector{String}=DEFAULT_CAT_NAMES)
    size(f.counts_cat, 4) == length(cat_names) ||
        error("ncat=$(size(f.counts_cat,4)) but $(length(cat_names)) names given — fix cat_names")
    return NamedTuple{Tuple(Symbol.(cat_names))}(
        ntuple(c -> f.counts_cat[:, :, :, c], length(cat_names)))
end

function scatter_truth(f::XenaFrame; primary_cat::Int=1)
    1 <= primary_cat <= size(f.counts_cat, 4) ||
        error("primary_cat=$primary_cat out of range 1..$(size(f.counts_cat,4))")
    s = sum(f.counts_cat; dims=4) .- f.counts_cat[:, :, :, primary_cat]
    return dropdims(s; dims=4)
end

function scatter_fraction(f::XenaFrame; primary_cat::Int=1)
    tot = Float64.(f.counts_total)
    s = Float64.(scatter_truth(f; primary_cat))
    return ifelse.(tot .> 0, s ./ tot, NaN)
end

function line_integrals(counts::AbstractArray{<:Integer,3},
                        flat::AbstractArray{<:Integer,3};
                        dark::Union{Nothing,AbstractArray,Number}=nothing,
                        s0::Union{Nothing,AbstractArray,Number}=nothing,
                        eps_floor::Float64=1e-6,
                        n_min::Int=10)
    size(counts) == size(flat) ||
        error("counts and flat must have identical [u,v,bin] axes")
    dk  = dark === nothing ? 0.0 : dark
    s0v = s0   === nothing ? 0.0 : s0
    num = Float64.(counts) .- dk .+ eps_floor
    den = Float64.(flat) .- s0v .- dk .+ eps_floor
    p = .-log.(num ./ den)
    clamp!(p, 0.0, -log(eps_floor))
    starved = Array{Bool}(dropdims(sum(Int, counts; dims=3) .< n_min; dims=3))
    return p, starved
end

starvation_mask(f::XenaFrame; n_min::Int=10) =
    Array{Bool}(dropdims(sum(Int, f.counts_total; dims=3) .< n_min; dims=3))

function ideal_transmission(view_f::XenaFrame, flat_f::XenaFrame; primary_cat::Int=1)
    n0 = Float64.(flat_f.ideal_cat[:, :, :, primary_cat])
    n  = Float64.(view_f.ideal_cat[:, :, :, primary_cat])
    eps = 1e-6
    p = .-log.((n .+ eps) ./ (n0 .+ eps))
    return clamp!(p, 0.0, -log(eps))
end

function poses_from_theta(theta_deg::Real, sod_mm::Real, sdd_mm::Real)
    a = -deg2rad(theta_deg)
    s, c = sin(a), cos(a)
    rz(v) = (c * v[1] - s * v[2], s * v[1] + c * v[2], v[3])
    src = rz((-Float64(sod_mm), 0.0, 0.0))
    det = rz((Float64(sdd_mm - sod_mm), 0.0, 0.0))
    return (src, det)
end

function stage1_view(view::Union{AbstractString,XenaFrame},
                     flat::Union{AbstractString,XenaFrame};
                     primary_cat::Int=1, kwargs...)
    f  = view isa AbstractString ? load_dat(view) : view
    fl = flat isa AbstractString ? load_dat(flat) : flat
    f.hdr.kind == 0  || error("expected kind==0 (view), got $(f.hdr.kind)")
    fl.hdr.kind == 1 || error("flat file must have kind==1")
    (f.hdr.nb == fl.hdr.nb && f.hdr.nu == fl.hdr.nu && f.hdr.nv == fl.hdr.nv) ||
        error("view/flat dimension mismatch: view nb=$(f.hdr.nb) nu=$(f.hdr.nu) nv=$(f.hdr.nv), flat nb=$(fl.hdr.nb) nu=$(fl.hdr.nu) nv=$(fl.hdr.nv)")
    p, mask = line_integrals(f.counts_total, fl.counts_total; kwargs...)
    src, det = poses_from_theta(f.hdr.theta_deg, f.hdr.sod_mm, f.hdr.sdd_mm)
    return (hdr = f.hdr,
            p = p,
            starved = mask,
            s_truth = scatter_truth(f; primary_cat),
            s0_truth = scatter_truth(fl; primary_cat),
            sf = scatter_fraction(f; primary_cat),
            p_ideal = ideal_transmission(f, fl; primary_cat),
            src_mm = src, det_mm = det,
            consistency = check_consistency(f))
end

function stage1_dir(dir::AbstractString, flat_path::AbstractString;
                    primary_cat::Int=1, kwargs...)
    files = sort(filter(x -> occursin(r"^view_\d+\.dat$", basename(x)),
                        readdir(dir; join=true)))
    isempty(files) && error("no view_*.dat files in $dir")
    flatf = load_dat(flat_path)
    flatf.hdr.kind == 1 || error("flat file must have kind==1")
    results = Vector{Any}(undef, length(files))
    Threads.@threads for i in eachindex(files)
        results[i] = stage1_view(files[i], flatf; primary_cat, kwargs...)
    end
    return results[sortperm([r.hdr.view_idx for r in results])]
end

const _NPY_DT = Dict(Float64 => "<f8", Float32 => "<f4", Int32 => "<i4",
                     UInt32 => "<u4", Int64 => "<i8", UInt64 => "<u8",
                     Bool => "|b1")

function save_npy(path::AbstractString, A::AbstractArray{T}) where {T}
    haskey(_NPY_DT, T) ||
        error("unsupported dtype $T — convert first, e.g. save_npy(p, Float64.(A))")
    shape = size(A)
    dict = "{'descr': '$(_NPY_DT[T])', 'fortran_order': True, " *
           "'shape': $(repr(Tuple(shape)))}"
    pad = (64 - (10 + ncodeunits(dict) + 1) % 64) % 64
    hlen = ncodeunits(dict) + pad + 1
    hdr = UInt8[0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, 0x01, 0x00]
    hdr = vcat(hdr, reinterpret(UInt8, [UInt16(hlen)]),
               codeunits(dict), fill(0x20, pad), [0x0A])
    @assert (10 + hlen) % 64 == 0
    open(path, "w") do io
        write(io, hdr)
        write(io, A)
    end
    return path
end

end

module XenaGPU

export stage1_all, init_vulkan_env!

using Vulkan
using ..XenaDat: save_npy
const VK = Vulkan

_unwrap(r) = VK.iserror(r) ? error(string(VK.unwrap_error(r))) : VK.unwrap(r)

function init_vulkan_env!()
    if Sys.isapple()
        if !haskey(ENV, "VK_ICD_FILENAMES")
            cands = String["/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json",
                           "/usr/local/etc/vulkan/icd.d/MoltenVK_icd.json"]
            sdk = joinpath(homedir(), "VulkanSDK")
            if isdir(sdk)
                for d in readdir(sdk; join=true, sort=true)
                    p = joinpath(d, "macOS", "share", "vulkan", "icd.d", "MoltenVK_icd.json")
                    isfile(p) && push!(cands, p)
                end
            end
            for p in cands
                if isfile(p)
                    ENV["VK_ICD_FILENAMES"] = p
                    @info "XenaGPU: using ICD $p"
                    break
                end
            end
        end
        ENV["MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS"] =
            get(ENV, "MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS", "0")
    end
    return nothing
end

mutable struct VkCtx
    inst
    dev
    queue
    qfam::UInt32
    memtype::UInt32
    pool
    device_name::String
end

function VkCtx()
    app = VK.ApplicationInfo(v"0.1", v"1.1", v"0.0";
                             application_name = "xena-analyzer", engine_name = "XenaGPU")
    exts = String[]
    r = VK.enumerate_instance_extension_properties()
    extlist = VK.iserror(r) ? [] : VK.unwrap(r)
    if any(e -> e.extension_name == "VK_KHR_portability_enumeration", extlist)
        push!(exts, "VK_KHR_portability_enumeration")
    end
    iflags = isempty(exts) ? 0 : VK.INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
    inst = _unwrap(VK.create_instance(VK.InstanceCreateInfo([], exts;
                                   application_info = app, flags = iflags)))
    devs = _unwrap(VK.enumerate_physical_devices(inst))
    isempty(devs) && error("no Vulkan devices")
    pd = devs[1]
    props = _unwrap(VK.get_physical_device_properties(pd))
    qfams = _unwrap(VK.get_physical_device_queue_family_properties(pd))
    qidx = findfirst(q -> (q.queue_flags & VK.QUEUE_COMPUTE_BIT) != 0, qfams)
    qfam = UInt32(qidx - 1)
    dev = _unwrap(VK.create_device(pd, VK.DeviceCreateInfo(
        [VK.DeviceQueueCreateInfo(qfam, [1.0f0])], [], [])))
    queue = _unwrap(VK.get_device_queue(dev, qfam, 0))
    mp = _unwrap(VK.get_physical_device_memory_properties(pd))
    mt = findfirst(t -> (t.property_flags & (VK.MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                             VK.MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                        (VK.MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK.MEMORY_PROPERTY_HOST_COHERENT_BIT),
                   mp.memory_types)
    mt === nothing && error("no host-visible coherent memory type")
    pool = _unwrap(VK.create_command_pool(dev, VK.CommandPoolCreateInfo(Int(qfam))))
    VkCtx(inst, dev, queue, qfam, UInt32(mt - 1), pool, String(props.device_name))
end

mutable struct GpuBuf
    buffer
    memory
    ptr::Ptr{Nothing}
    nbytes::Int
end

function GpuBuf(ctx::VkCtx, nbytes::Integer)
    nbytes > 0 || error("zero-size buffer")
    buf = _unwrap(VK.create_buffer(ctx.dev, VK.BufferCreateInfo(
        nbytes, VK.BUFFER_USAGE_STORAGE_BUFFER_BIT, VK.SHARING_MODE_EXCLUSIVE, UInt32[])))
    reqs = _unwrap(VK.get_buffer_memory_requirements(ctx.dev, buf))
    alloc = max(Int(nbytes), Int(reqs.size))
    mem = _unwrap(VK.allocate_memory(ctx.dev, VK.MemoryAllocateInfo(alloc, ctx.memtype)))
    _unwrap(VK.bind_buffer_memory(ctx.dev, buf, mem, 0))
    ptr = _unwrap(VK.map_memory(ctx.dev, mem, 0, alloc))
    return GpuBuf(buf, mem, ptr, Int(nbytes))
end

upload!(b::GpuBuf, a::AbstractArray{UInt32}) =
    (unsafe_wrap(Array{UInt32}, Ptr{UInt32}(b.ptr), b.nbytes ÷ 4) .= vec(a); b)
upload!(b::GpuBuf, a::AbstractArray{Float32}) =
    (unsafe_wrap(Array{Float32}, Ptr{Float32}(b.ptr), b.nbytes ÷ 4) .= vec(a); b)
upload!(b::GpuBuf, a::AbstractArray{Float64}) =
    (unsafe_wrap(Array{Float32}, Ptr{Float32}(b.ptr), b.nbytes ÷ 4) .= Float32.(a); b)

readback(b::GpuBuf, ::Type{UInt32}) = copy(unsafe_wrap(Array{UInt32}, Ptr{UInt32}(b.ptr), b.nbytes ÷ 4))
readback(b::GpuBuf, ::Type{Float32}) = copy(unsafe_wrap(Array{Float32}, Ptr{Float32}(b.ptr), b.nbytes ÷ 4))

mutable struct Kernel
    pipeline
    layout
    dsl
    dset
    pool
    nbufs::Int
    pcbytes::Int
end

function Kernel(ctx::VkCtx, spv_path::AbstractString, nbufs::Int, pcbytes::Int)
    code = reinterpret(UInt32, read(spv_path))
    isempty(code) && error("no SPIR-V at $spv_path — run Analyzer/build_shaders.sh")
    sm = _unwrap(VK.create_shader_module(ctx.dev,
                 VK.ShaderModuleCreateInfo(4 * length(code), code)))
    bindings = [VK.DescriptorSetLayoutBinding(UInt32(b - 1),
                 VK.DESCRIPTOR_TYPE_STORAGE_BUFFER, UInt32(1),
                 VK.SHADER_STAGE_COMPUTE_BIT, C_NULL) for b in 1:nbufs]
    dsl = _unwrap(VK.create_descriptor_set_layout(ctx.dev,
                 VK.DescriptorSetLayoutCreateInfo(bindings)))
    pcr = VK.PushConstantRange(VK.SHADER_STAGE_COMPUTE_BIT, UInt32(0), UInt32(pcbytes))
    pl = _unwrap(VK.create_pipeline_layout(ctx.dev,
                 VK.PipelineLayoutCreateInfo([dsl], [pcr])))
    stage = VK.PipelineShaderStageCreateInfo(VK.SHADER_STAGE_COMPUTE_BIT, sm, "main")
    pipes = _unwrap(VK.create_compute_pipelines(ctx.dev,
                [VK.ComputePipelineCreateInfo(stage, pl, -1)]))
    pipe = first(pipes)
    pool = _unwrap(VK.create_descriptor_pool(ctx.dev,
                 VK.DescriptorPoolCreateInfo(1,
                 [VK.DescriptorPoolSize(VK.DESCRIPTOR_TYPE_STORAGE_BUFFER, nbufs)])))
    dset = _unwrap(VK.allocate_descriptor_sets(ctx.dev,
                 VK.DescriptorSetAllocateInfo(pool, [dsl])))[1]
    return Kernel(pipe, pl, dsl, dset, pool, nbufs, pcbytes)
end

function bind!(ctx::VkCtx, k::Kernel, bufs::Vector{GpuBuf})
    length(bufs) == k.nbufs || error("kernel expects $(k.nbufs) buffers, got $(length(bufs))")
    infos = [VK.DescriptorBufferInfo(b.buffer, 0, UInt64(max(b.nbytes, 4))) for b in bufs]
    writes = [VK.WriteDescriptorSet(k.dset, UInt32(i - 1), 0,
               VK.DESCRIPTOR_TYPE_STORAGE_BUFFER, [], [infos[i]], [])
              for i in eachindex(bufs)]
    VK.update_descriptor_sets(ctx.dev, writes, [])
    return k
end

function dispatch!(ctx::VkCtx, k::Kernel, nelem::Int, push::Vector{UInt8};
                   wgsize::Int = 256)
    length(push) == k.pcbytes || error("push-constant size mismatch")
    cbs = _unwrap(VK.allocate_command_buffers(ctx.dev,
          VK.CommandBufferAllocateInfo(ctx.pool, VK.COMMAND_BUFFER_LEVEL_PRIMARY, 1)))
    cb = cbs[1]
    _unwrap(VK.begin_command_buffer(cb, VK.CommandBufferBeginInfo()))
    VK.cmd_bind_pipeline(cb, VK.PIPELINE_BIND_POINT_COMPUTE, k.pipeline)
    VK.cmd_bind_descriptor_sets(cb, VK.PIPELINE_BIND_POINT_COMPUTE, k.layout,
                                UInt32(0), [k.dset], [])
    GC.@preserve push begin
        VK.cmd_push_constants(cb, k.layout, VK.SHADER_STAGE_COMPUTE_BIT,
                              UInt32(0), UInt32(k.pcbytes), Ptr{Nothing}(pointer(push)))
    end
    VK.cmd_dispatch(cb, cld(nelem, wgsize), 1, 1)
    _unwrap(VK.end_command_buffer(cb))
    _unwrap(VK.queue_submit(ctx.queue, [VK.SubmitInfo(Vulkan.Semaphore[], Vulkan.PipelineStageFlag[], [cb], Vulkan.Semaphore[])]))
    _unwrap(VK.device_wait_idle(ctx.dev))
    return nothing
end

function stage1_all(counts::Array{UInt32,4}, cats::Array{UInt32,5},
                    flat::Array{UInt32,3}, dark::Union{Nothing,Array{<:AbstractFloat,2}};
                    primary_cat::Int = 1,
                    eps_floor::Float64 = 1e-6,
                    n_min::Int = 10,
                    s0::Real = 0.0,
                    shader_dir::AbstractString = @__DIR__)
    nu, nv, nb, nviews = size(counts)
    ncat = size(cats, 4)
    n = nu * nv * nb * nviews
    npx = nu * nv
    darkOn = dark === nothing ? 0.0f0 : 1.0f0

    ctx = try
        VkCtx()
    catch e
        @warn "XenaGPU: no usable Vulkan device — falling back to CPU" exception = e
        return nothing
    end
    @info "XenaGPU: compute device = $(ctx.device_name)"

    k1 = Kernel(ctx, joinpath(shader_dir, "shaders", "xena_stage1.spv"), 5, 48)
    k2 = Kernel(ctx, joinpath(shader_dir, "shaders", "xena_scatter.spv"), 2, 16)

    bCounts = GpuBuf(ctx, 4n)
    bCats   = GpuBuf(ctx, 4 * n * ncat)
    bI0     = GpuBuf(ctx, 4 * npx * nb)
    bDark   = GpuBuf(ctx, 4 * npx)
    bP      = GpuBuf(ctx, 4n)
    bStarv  = GpuBuf(ctx, 4 * npx * nviews)
    bS      = GpuBuf(ctx, 4n)

    upload!(bCounts, counts)
    upload!(bCats, cats)
    upload!(bI0, flat)
    upload!(bDark, dark === nothing ? zeros(Float32, npx) : Float32.(vec(dark)))

    bind!(ctx, k1, [bCounts, bI0, bDark, bP, bStarv])
    pc1 = UInt32[nu, nv, nb, n,
                 reinterpret(UInt32, Float32(eps_floor)),
                 reinterpret(UInt32, Float32(-log(eps_floor))),
                 n_min, reinterpret(UInt32, darkOn),
                 reinterpret(UInt32, Float32(s0)), 0, 0, 0]
    dispatch!(ctx, k1, n, Vector{UInt8}(reinterpret(UInt8, pc1)))

    bind!(ctx, k2, [bCats, bS])
    pc2 = UInt32[n, ncat, primary_cat - 1, n ÷ nviews]
    dispatch!(ctx, k2, n, Vector{UInt8}(reinterpret(UInt8, pc2)))

    p = readback(bP, Float32)
    s = readback(bS, Float32)
    st = readback(bStarv, UInt32)
    p4 = reshape(p, nu, nv, nb, nviews)
    s4 = reshape(s, nu, nv, nb, nviews)
    starved = reshape(st .!= 0, nu, nv, nviews)
    return (p = p4, s_truth = s4, starved = starved, device = ctx.device_name)
end


function canary()
    ctx = VkCtx()
    k = Kernel(ctx, joinpath(@__DIR__, "shaders", "xena_canary.spv"), 1, 16)
    buf = GpuBuf(ctx, 256)
    bind!(ctx, k, [buf])
    push = Vector{UInt8}(reinterpret(UInt8, UInt32[32, 0, 0, 0]))
    dispatch!(ctx, k, 32, push)
    ok = all(unsafe_wrap(Array{Float32}, Ptr{Float32}(buf.ptr), 32) .== 0.0f0)
    return ok
end

function canary_ok(tmo::Real = 120)
    code = "include($(repr(abspath(joinpath(@__DIR__, "flat_dark_correction.jl"))))); " *
           "using .XenaGPU; " *
           "XenaGPU.init_vulkan_env!(); " *
           "exit(XenaGPU.canary() ? 0 : 1)"
    cmd = `$(Base.julia_cmd()) --project=$(dirname(abspath(joinpath(@__DIR__, "Project.toml")))) -e $code`
    proc = run(pipeline(ignorestatus(cmd); stdout = devnull, stderr = devnull); wait = false)
    t0 = time()
    while process_running(proc) && time() - t0 < tmo
        sleep(0.05)
    end
    if process_running(proc)
        kill(proc)
        return (false, "GPU canary timed out")
    end
    return success(proc) ? (true, "GPU compute path OK") :
           (false, "GPU canary failed (driver submit path)")
end

end


using .XenaDat
using .XenaGPU

function main(args::Vector{String})
    dat_dir = isempty(args) ? "out_container_800m_prod" : args[1]
    dat_dir = startswith(dat_dir, "--") ? "out_container_800m_prod" : dat_dir
    out_dir = "analyzed"
    check = false
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--check"
            check = true
        elseif a == "--out" && i < length(args)
            out_dir = args[i + 1]; i += 1
        elseif !startswith(a, "--") && basename(abspath(dat_dir)) == basename(abspath(a))
        elseif !startswith(a, "--") && i == 1
            dat_dir = a
        end
        i += 1
    end
    out_dir = joinpath(dat_dir, out_dir)
    mkpath(out_dir)

    println("== XENA stage-1 analyzer (Vulkan GPU + CPU fallback) ==")
    println("dat dir: ", dat_dir)

    t0 = time()
    flat_path = joinpath(dat_dir, "flat.dat")
    isfile(flat_path) || error("no flat.dat in $dat_dir")
    flatf = load_dat(flat_path)
    files = sort(filter(x -> occursin(r"^view_\d+\.dat$", basename(x)),
                        readdir(dat_dir; join=true)))
    isempty(files) && error("no view_*.dat files in $dat_dir")
    frames = Vector{XenaFrame}(undef, length(files))
    Threads.@threads for i in eachindex(files)
        frames[i] = load_dat(files[i])
    end
    order = sortperm([Int(f.hdr.view_idx) for f in frames])
    frames = frames[order]
    t_load = time() - t0
    nu, nv, nb = Int(flatf.hdr.nu), Int(flatf.hdr.nv), Int(flatf.hdr.nb)
    ncat = Int(frames[1].hdr.ncat)
    V = length(frames)
    println("loaded $V views + flat: $nu x $nv px, $nb bins, $ncat cats ($(round(t_load; digits=1)) s)")

    counts = cat([f.counts_total for f in frames]...; dims = 4)
    cats   = cat([f.counts_cat   for f in frames]...; dims = 5)

    t0 = time()
    gpu = nothing
    ok, why = XenaGPU.canary_ok()
    if ok
        gpu = try
            XenaGPU.stage1_all(counts, cats, flatf.counts_total, nothing;
                               primary_cat = 1, eps_floor = 1e-6, n_min = 10)
        catch e
            @warn "GPU stage failed — CPU fallback" exception = e
            nothing
        end
    else
        @info "XenaGPU: $why — using CPU path"
    end
    mode = gpu === nothing ? "CPU (fallback)" : "GPU: $(gpu.device)"
    if gpu !== nothing
        p, s_truth, starved = gpu.p, gpu.s_truth, gpu.starved
        s0_truth = scatter_truth(flatf; primary_cat = 1)
    end
    t_gpu = time() - t0

    if gpu === nothing
        t0 = time()
        res = stage1_dir(dat_dir, flat_path; eps_floor = 1e-6, n_min = 10)
        p = cat([r.p for r in res]...; dims = 4)
        s_truth = cat([r.s_truth for r in res]...; dims = 4)
        starved = cat([r.starved for r in res]...; dims = 3)
        s0_truth = res[1].s0_truth
        t_gpu = time() - t0
    end

    tot = sum(Int, counts)
    stot = sum(Int, s_truth)
    sf = tot > 0 ? stot / tot : NaN
    nstarv = count(starved)
    cons = [check_consistency(f) for f in frames[1:1]]
    println("mode: ", mode)
    println("total measured counts: ", tot, "   scatter fraction (truth): ",
            round(sf * 100; digits = 3), "%")
    println("starved pixels (< 10 counts/view): ", nstarv, " of ", nu * nv * V,
            " ($(round(100 * nstarv / (nu * nv * V); digits = 2))%)")
    println("countsCat vs countsTotal (view 0): mismatch_frac = ",
            round(cons[1].mismatch_frac; digits = 4),
            "  max_abs = ", cons[1].max_abs)

    if check && gpu !== nothing
        res = stage1_dir(dat_dir, flat_path; eps_floor = 1e-6, n_min = 10)
        pcpu = cat([r.p for r in res]...; dims = 4)
        dp = maximum(abs.(Float64.(p) .- pcpu))
        println("cross-check max|p_gpu - p_cpu| = ", round(dp; digits = 6))
    end

    save_npy(joinpath(out_dir, "p.npy"), Float32.(p))
    save_npy(joinpath(out_dir, "s_truth.npy"), Float32.(s_truth))
    save_npy(joinpath(out_dir, "starved.npy"), starved)
    pideal = cat([ideal_transmission(f, flatf; primary_cat = 1) for f in frames]...;
                 dims = 4)
    save_npy(joinpath(out_dir, "p_ideal.npy"), Float32.(pideal))
    open(joinpath(out_dir, "report.txt"), "w") do io
        println(io, "XENA stage-1 report")
        println(io, "dat_dir: ", dat_dir)
        println(io, "mode: ", mode)
        println(io, "views: ", V, "  nu x nv: $nu x $nv  bins: ", nb,
                "  cats: ", ncat)
        println(io, "theta_deg: ", [round(Float64(f.hdr.theta_deg); digits = 2) for f in frames])
        println(io, "sdd_mm: ", flatf.hdr.sdd_mm, "  sod_mm: ", flatf.hdr.sod_mm)
        println(io, "bin_edges_kev: ", flatf.hdr.bin_edges_kev)
        println(io, "total_counts: ", tot)
        println(io, "scatter_fraction_truth: ", sf)
        println(io, "starved_pixels: ", nstarv, " / ", nu * nv * V)
        println(io, "t_load_s: ", round(t_load; digits = 2))
        println(io, "t_compute_s: ", round(t_gpu; digits = 2))
        println(io, "flat n_events: ", flatf.hdr.n_events)
    end
    bin_lo, bin_hi = 2, 4
    y_lo = sum(Int, [sum(f.counts_total[:, :, bin_lo]) for f in frames])
    y_hi = sum(Int, [sum(f.counts_total[:, :, bin_hi]) for f in frames])
    f_lo = sum(Int, flatf.counts_total[:, :, bin_lo]) * (frames[1].hdr.n_events / flatf.hdr.n_events)
    f_hi = sum(Int, flatf.counts_total[:, :, bin_hi]) * (frames[1].hdr.n_events / flatf.hdr.n_events)
    if y_lo > 0 && y_hi > 0 && f_lo > 0 && f_hi > 0
        R = log(y_lo / y_hi) - log(f_lo / f_hi)
        snr = abs(R) / sqrt(1.0 / y_lo + 1.0 / y_hi)
        cls = R < 0.02 ? "organic" : R < 0.15 ? "light_metal" : "dense_metal"
        println("R-value (bin$(bin_lo-1)/bin$(bin_hi-1)): R = ", round(R; digits=4),
                "  (SNR = ", round(snr; digits=1), ")  -> ", cls)
        open(joinpath(out_dir, "report.txt"), "a") do io
            println(io, "r_value: ", R)
            println(io, "r_value_snr: ", snr)
            println(io, "classification: ", cls)
        end
    end

    println("outputs -> ", out_dir, "  (p.npy, s_truth.npy, starved.npy, p_ideal.npy, report.txt)")
    println("compute time ($(mode)): ", round(t_gpu; digits = 2), " s")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
