// Volumes drawn into the game's frame (D3D11): 3D textures from the add-on's volume file, raymarched against the
// scene depth over the HDR scene colour, after the translucents and particles and before post processing (bloom,
// tonemap). Included by capture_dx11.c.
//
// Our draw runs inside the game's own command stream, so it runs under a state object of its own
// (ID3D11DeviceContext1::SwapDeviceContextState): the game's bindings come back untouched. Shaders compile at
// runtime with the game's own d3dcompiler_47.dll.
//
// The camera comes from the main view's setup (vol_camera), not from Blender: it is what the game drew with, also
// when Blender doesn't override it. The game sets up a view on its main thread up to a frame before the render thread
// draws it, so a moving camera leaves the volume up to a frame behind; renders hold the camera still.

#define DEVICE_CREATE_TEXTURE3D 6
#define DEVICE_CREATE_SHADER_RESOURCE_VIEW 7
#define DEVICE_CREATE_VERTEX_SHADER 12
#define DEVICE_CREATE_PIXEL_SHADER 15
#define DEVICE_CREATE_BLEND_STATE 20
#define DEVICE_CREATE_DEPTH_STENCIL_STATE 21
#define DEVICE_CREATE_RASTERIZER_STATE 22
#define DEVICE_CREATE_SAMPLER_STATE 23
#define DEVICE1_CREATE_DEVICE_CONTEXT_STATE 47
#define CONTEXT_GET_DEVICE 3
#define CONTEXT_PS_SET_SHADER 9
#define CONTEXT_PS_SET_SAMPLERS 10
#define CONTEXT_VS_SET_SHADER 11
#define CONTEXT_DRAW 13
#define CONTEXT_PS_SET_CONSTANT_BUFFERS 16
#define CONTEXT_IA_SET_PRIMITIVE_TOPOLOGY 24
#define CONTEXT_OM_SET_BLEND_STATE 35
#define CONTEXT_OM_SET_DEPTH_STENCIL_STATE 36
#define CONTEXT_RS_SET_STATE 43
#define CONTEXT_RS_SET_VIEWPORTS 44
#define CONTEXT1_SWAP_DEVICE_CONTEXT_STATE 131
#define BLOB_POINTER 3
#define BLOB_SIZE 4

static const GUID kIID_ID3D11Device1 = {0xa04bfb29, 0x08ef, 0x43d6, {0xa4, 0x9c, 0xa9, 0xbd, 0xbd, 0xcb, 0xe6, 0x86}};

typedef HRESULT(__stdcall *D3DCompileFn)(const void *, u64, const char *, const void *, void *, const char *,
                                         const char *, u32, u32, void **, void **);

// Texels: rgb the light a unit of the volume sends toward the camera (already lit), a its extinction per game unit.
// Each step adds T (1 - exp(-a ds)) rgb and takes that much of T; the result is premultiplied over the scene. The
// march jitters its start per pixel (fixed pattern, so a still camera gives a still image) and stops at the scene
// depth, so walls, props and heroes in front hide the volume.
static const char kVolumeShader[] =
    "Texture2D<float> depth : register(t0);\n"
    "Texture3D<float4> grid : register(t1);\n"
    "SamplerState linear_clamp : register(s0);\n"
    "cbuffer Volume : register(b0) {\n"
    "    float4 eye;     // xyz, near plane\n"
    "    float4 view;    // pitch, yaw, roll (radians), tan of half the horizontal fov\n"
    "    float4 box0, box1, box2;  // game space -> box [0, 1]^3, rows\n"
    "    float4 screen;  // width, height, tan of half the vertical fov, box units per step\n"
    "    float4 march;   // max steps\n"
    "};\n"
    "float4 vs(uint id : SV_VertexID) : SV_Position {\n"
    "    float2 uv = float2((id << 1) & 2, id & 2);\n"
    "    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);\n"
    "}\n"
    "float4 ps(float4 pos : SV_Position) : SV_Target {\n"
    "    float sp, cp, sy, cy, sr, cr;\n"
    "    sincos(view.x, sp, cp); sincos(view.y, sy, cy); sincos(view.z, sr, cr);\n"
    "    float3 forward = float3(cp * cy, cp * sy, -sp);\n"
    "    float3 right = float3(-sr * sp * cy + cr * sy, -sr * sp * sy - cr * cy, -sr * cp);\n"
    "    float3 up = float3(cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp);\n"
    "    float2 ndc = float2(pos.x / screen.x * 2 - 1, 1 - pos.y / screen.y * 2);\n"
    "    float3 dir = forward + right * (ndc.x * view.w) + up * (ndc.y * screen.z);  // view z 1\n"
    "    float d = depth.Load(int3(pos.xy, 0));\n"
    "    float scene = d > 0 ? eye.w / d : 1e30;  // reversed infinite Z\n"
    "    float3 o = float3(dot(box0.xyz, eye.xyz) + box0.w, dot(box1.xyz, eye.xyz) + box1.w,\n"
    "                      dot(box2.xyz, eye.xyz) + box2.w);\n"
    "    float3 v = float3(dot(box0.xyz, dir), dot(box1.xyz, dir), dot(box2.xyz, dir));\n"
    "    float3 inv = 1 / v;\n"
    "    float3 ta = -o * inv, tb = (1 - o) * inv;\n"
    "    float3 lo = min(ta, tb), hi = max(ta, tb);\n"
    "    float t0 = max(max(lo.x, lo.y), max(lo.z, eye.w));\n"
    "    float t1 = min(min(hi.x, hi.y), min(hi.z, scene));\n"
    "    if (t1 <= t0) discard;\n"
    "    float n = min(ceil((t1 - t0) * length(v) / screen.w), march.x);\n"
    "    float dt = (t1 - t0) / max(n, 1);\n"
    "    float ds = dt * length(dir);\n"
    "    float t = t0 + dt * frac(52.9829189 * frac(dot(pos.xy, float2(0.06711056, 0.00583715))));\n"
    "    float T = 1;\n"
    "    float3 L = 0;\n"
    "    [loop] for (float i = 0; i < n; i++) {\n"
    "        float4 s = grid.SampleLevel(linear_clamp, o + v * t, 0);\n"
    "        float a = 1 - exp(-s.a * ds);\n"
    "        L += T * a * s.rgb;\n"
    "        T *= 1 - a;\n"
    "        if (T < 0.002) break;\n"
    "        t += dt;\n"
    "    }\n"
    "    if (T > 0.999) discard;\n"
    "    return float4(L, 1 - T);\n"
    "}\n";

struct BlendTarget {
    u32 enable, src, dst, op, src_alpha, dst_alpha, op_alpha;
    u8 mask, pad[3];
};
struct BlendDesc {
    u32 alpha_to_coverage, independent;
    struct BlendTarget targets[8];
};
struct StencilOp {
    u32 fail, depth_fail, pass, func;
};
struct DepthStencilDesc {
    u32 depth, write_mask, func, stencil;
    u8 read, write, pad[2];
    struct StencilOp front, back;
};
struct RasterizerDesc {
    u32 fill, cull, ccw;
    i32 bias;
    float bias_clamp, slope_bias;
    u32 clip, scissor, multisample, aa_lines;
};
struct SamplerDesc {
    u32 filter, address_u, address_v, address_w;
    float lod_bias;
    u32 anisotropy, compare;
    float border[4], min_lod, max_lod;
};
struct SrvDesc {
    u32 format, dimension, most_detailed_mip, mips, pad[2];
};
struct Texture3DDesc {
    u32 width, height, depth, mips, format, usage, bind, cpu_access, misc;
};
struct Viewport {
    float x, y, w, h, min_depth, max_depth;
};

// The add-on's volume file: a header, VOL_MAX records, then each volume's texels (RGBA16F, x fastest, then y, z).
struct VolumeHeader {
    char magic[4];  // "DLVX"
    u32 version, count, pad;
};
struct VolumeRecord {
    u32 nx, ny, nz, flags;
    u64 offset, size;     // texels, from the file's start
    float box[12];        // game space -> box [0, 1]^3, rows of a 3x4
    float step, max_steps, pad[2];  // box units per step
};
#define VOL_VERSION 1
#define VOL_MAX 8

#define VOL_DRAW 1
#define VOL_PROBE 2  // log one frame's clears, binds, reads and depth copies of the scene colour

struct VolumeConstants {
    float eye[4], view[4], box[12], screen[4], march[4];
};

static struct {
    volatile u32 mode;  // VOL_*
    u32 probe;          // VOL_PROBE: frames seen (the second one is logged)
    void *scene;        // this frame's HDR scene colour texture (compared only, held through rtv)
    // the frame so far: 1 the scene colour was read (the forward pass's refraction copy), 2 a clear since (post
    // processing started)
    u32 phase;
    u32 drawn_now, frames_drawn;
    volatile u32 lock;
    void *rtv;  // the HDR scene colour of this frame's scene clear, referenced
    u32 drawn, failed;
    void *vs, *ps, *blend, *depth_state, *raster, *sampler, *state, *constants;
    void *depth, *depth_srv;
    u32 depth_w, depth_h, depth_format;
    // the add-on's file and what of it is on the GPU
    volatile u32 want_seq, uploaded_seq;
    float near_z;
    u64 file_size;
    WCHAR path[290];
    volatile u32 path_lock;
    u32 count;
    struct {
        void *texture, *srv;
        u32 nx, ny, nz;
        struct VolumeRecord record;
    } volumes[VOL_MAX];
    // main view, from vol_camera (sequence lock: odd while writing)
    volatile u32 camera_seq;
    float origin[3], angles[3], fov;
    char message[64];
} gVol;

static void vol_fail(const char *text) {
    gVol.failed = 1;
    u32 i = 0;
    for (; text[i] && i < sizeof(gVol.message) - 1; i++)
        gVol.message[i] = text[i];
    gVol.message[i] = 0;
    log_line(text);
}

static void vol_message(const char *text) {
    u32 i = 0;
    for (; text[i] && i < sizeof(gVol.message) - 1; i++)
        gVol.message[i] = text[i];
    gVol.message[i] = 0;
}

static void vol_lock(void) {
    while (__atomic_exchange_n(&gVol.lock, 1, __ATOMIC_ACQUIRE))
        ;
}

static void vol_unlock(void) {
    __atomic_store_n(&gVol.lock, 0, __ATOMIC_RELEASE);
}

// Main thread, in the main view's setup, after Blender's camera went in.
static void vol_camera(uptr view) {
    if (!gVol.mode)
        return;
    __atomic_fetch_add(&gVol.camera_seq, 1, __ATOMIC_ACQ_REL);
    memcpy(gVol.origin, (void *)(view + VIEW_ORIGIN), 12);
    memcpy(gVol.angles, (void *)(view + VIEW_ANGLES), 12);
    gVol.fov = *(float *)(view + VIEW_FOV);
    __atomic_fetch_add(&gVol.camera_seq, 1, __ATOMIC_ACQ_REL);
}

static void *vol_compile(D3DCompileFn compile, const char *entry, const char *target) {
    void *code = 0, *errors = 0;
    HRESULT hr = compile(kVolumeShader, sizeof(kVolumeShader) - 1, "dlr_volume", 0, 0, entry, target, 0, 0, &code,
                         &errors);
    if (errors) {
        log_line((const char *)((void *(__stdcall *)(void *))VT(errors, BLOB_POINTER))(errors));
        RELEASE(errors);
    }
    return hr < 0 ? 0 : code;
}

static int vol_setup(void *device) {
    HANDLE dll = GetModuleHandleW(L"d3dcompiler_47.dll");
    if (!dll)
        dll = LoadLibraryExW(L"d3dcompiler_47.dll", 0, 0);
    D3DCompileFn compile = dll ? (D3DCompileFn)GetProcAddress(dll, "D3DCompile") : 0;
    if (!compile)
        return vol_fail("volume: no D3DCompile (d3dcompiler_47.dll)"), 0;
    void *vs_code = vol_compile(compile, "vs", "vs_5_0"), *ps_code = vol_compile(compile, "ps", "ps_5_0");
    int ok = vs_code && ps_code;
    if (ok) {
        typedef void *(__stdcall * Pointer)(void *);
        typedef u64(__stdcall * Size)(void *);
        typedef HRESULT(__stdcall * CreateShader)(void *, const void *, u64, void *, void **);
        ok = ((CreateShader)VT(device, DEVICE_CREATE_VERTEX_SHADER))(
                 device, ((Pointer)VT(vs_code, BLOB_POINTER))(vs_code), ((Size)VT(vs_code, BLOB_SIZE))(vs_code), 0,
                 &gVol.vs) >= 0 &&
             ((CreateShader)VT(device, DEVICE_CREATE_PIXEL_SHADER))(
                 device, ((Pointer)VT(ps_code, BLOB_POINTER))(ps_code), ((Size)VT(ps_code, BLOB_SIZE))(ps_code), 0,
                 &gVol.ps) >= 0;
    }
    if (vs_code)
        RELEASE(vs_code);
    if (ps_code)
        RELEASE(ps_code);
    if (!ok)
        return vol_fail("volume: shader compile/create failed"), 0;

    struct BlendDesc blend = {0};
    blend.targets[0] = (struct BlendTarget){1, 2, 6, 1, 1, 2, 1, 0x7, {0}};  // premultiplied: ONE, INV_SRC_ALPHA; rgb
    struct DepthStencilDesc depth = {0, 0, 8, 0, 0xff, 0xff, {0}, {1, 1, 1, 8}, {1, 1, 1, 8}};
    struct RasterizerDesc raster = {3, 1, 0, 0, 0, 0, 1, 0, 0, 0};
    struct SamplerDesc sampler = {0x15, 3, 3, 3, 0, 1, 1, {0}, 0, 3.402823466e38f};  // trilinear, clamp
    typedef HRESULT(__stdcall * CreateState)(void *, const void *, void **);
    ok = ((CreateState)VT(device, DEVICE_CREATE_BLEND_STATE))(device, &blend, &gVol.blend) >= 0 &&
         ((CreateState)VT(device, DEVICE_CREATE_DEPTH_STENCIL_STATE))(device, &depth, &gVol.depth_state) >= 0 &&
         ((CreateState)VT(device, DEVICE_CREATE_RASTERIZER_STATE))(device, &raster, &gVol.raster) >= 0 &&
         ((CreateState)VT(device, DEVICE_CREATE_SAMPLER_STATE))(device, &sampler, &gVol.sampler) >= 0;
    if (!ok)
        return vol_fail("volume: could not create the draw states"), 0;

    struct BufferDesc constants = {sizeof(struct VolumeConstants), D3D11_USAGE_DEFAULT, 4, 0, 0, 0};  // CONSTANT
    if (((DxCreateBuffer)VT(device, DEVICE_CREATE_BUFFER))(device, &constants, 0, &gVol.constants) < 0)
        return vol_fail("volume: could not create the constant buffer"), 0;

    void *device1 = 0;
    if (((HRESULT(__stdcall *)(void *, const GUID *, void **))VT(device, 0))(device, &kIID_ID3D11Device1, &device1) <
            0 ||
        !device1)
        return vol_fail("volume: no ID3D11Device1"), 0;
    u32 level = 0xb000, chosen = 0;
    HRESULT hr = ((HRESULT(__stdcall *)(void *, u32, const u32 *, u32, u32, const GUID *, u32 *, void **))VT(
        device1, DEVICE1_CREATE_DEVICE_CONTEXT_STATE))(device1, 0, &level, 1, 7, &kIID_ID3D11Device, &chosen,
                                                       &gVol.state);
    RELEASE(device1);
    if (hr < 0 || !gVol.state)
        return vol_fail("volume: could not create a device context state"), 0;
    log_line("volume: shaders and states ready");
    return 1;
}

// A shader-readable copy of the scene depth (the game's isn't bindable).
static int vol_depth(void *context, void *device, void *source, const struct TextureDesc *desc) {
    if (!gVol.depth || desc->width != gVol.depth_w || desc->height != gVol.depth_h ||
        desc->format != gVol.depth_format) {
        if (gVol.depth_srv)
            RELEASE(gVol.depth_srv);
        if (gVol.depth)
            RELEASE(gVol.depth);
        gVol.depth = gVol.depth_srv = 0;
        int d32 = desc->format == 19 || desc->format == 20;
        struct TextureDesc copy = *desc;
        copy.format = d32 ? 19 : 44;  // R32G8X24_TYPELESS / R24G8_TYPELESS
        copy.usage = D3D11_USAGE_DEFAULT;
        copy.bind = D3D11_BIND_SHADER_RESOURCE;
        copy.cpu_access = copy.misc = 0;
        struct SrvDesc srv = {d32 ? 21u : 46u, 4, 0, 1, {0}};  // R32_FLOAT_X8X24 / R24_UNORM_X8, TEXTURE2D
        if (((HRESULT(__stdcall *)(void *, const struct TextureDesc *, const void *, void **))VT(
                device, DEVICE_CREATE_TEXTURE2D))(device, &copy, 0, &gVol.depth) < 0 ||
            ((HRESULT(__stdcall *)(void *, void *, const struct SrvDesc *, void **))VT(
                device, DEVICE_CREATE_SHADER_RESOURCE_VIEW))(device, gVol.depth, &srv, &gVol.depth_srv) < 0)
            return vol_fail("volume: could not create the depth copy"), 0;
        gVol.depth_w = desc->width;
        gVol.depth_h = desc->height;
        gVol.depth_format = desc->format;
        dx_log_counts("volume: depth ", desc->width, " x ", desc->height, ", format ", desc->format);
    }
    ((DxCopy)dx_context_original(context, CONTEXT_COPY_RESOURCE))(context, gVol.depth, source);
    return 1;
}

static void vol_release_slot(u32 i) {
    if (gVol.volumes[i].srv)
        RELEASE(gVol.volumes[i].srv);
    if (gVol.volumes[i].texture)
        RELEASE(gVol.volumes[i].texture);
    gVol.volumes[i].srv = gVol.volumes[i].texture = 0;
    gVol.volumes[i].nx = gVol.volumes[i].ny = gVol.volumes[i].nz = 0;
}

// Render thread: the add-on's file into 3D textures. UpdateSubresource copies the texels at the call, so the file
// is unmapped right after. The caller reports the seq taken only after this returns: the add-on writes its next
// file once it is (a file cut short under the copy faulted it: user's animation render 2026-12-11), and it writes
// each file anew under one of two names, never into the one last sent.
static void vol_upload(void *context, void *device) {
    WCHAR path[290];
    while (__atomic_exchange_n(&gVol.path_lock, 1, __ATOMIC_ACQUIRE))
        ;
    memcpy(path, gVol.path, sizeof(path));
    u64 size = gVol.file_size;
    __atomic_store_n(&gVol.path_lock, 0, __ATOMIC_RELEASE);
    gVol.count = 0;
    HANDLE file = CreateFileW(path, 0x80000000, 7, 0, 3, 0x80, 0);  // GENERIC_READ, OPEN_EXISTING
    if (file == (HANDLE)-1)
        return vol_message("volume: could not open the volume file");
    i64 on_disk = 0;
    if (!GetFileSizeEx(file, &on_disk) || (u64)on_disk < size) {
        CloseHandle(file);
        return vol_message("volume: the volume file is shorter than sent");
    }
    HANDLE mapping = size ? CreateFileMappingW(file, 0, 2, (DWORD)(size >> 32), (DWORD)size, 0) : 0;
    const u8 *data = mapping ? MapViewOfFile(mapping, 4, 0, 0, size) : 0;
    if (!data) {
        if (mapping)
            CloseHandle(mapping);
        CloseHandle(file);
        return vol_message("volume: could not map the volume file");
    }
    const struct VolumeHeader *header = (const struct VolumeHeader *)data;
    u32 count = 0, listed = 0;
    if (size >= sizeof(*header) + VOL_MAX * sizeof(struct VolumeRecord) && bytes_equal((const u8 *)header->magic,
                                                                                      (const u8 *)"DLVX", 4) &&
        header->version == VOL_VERSION)
        listed = count = header->count < VOL_MAX ? header->count : VOL_MAX;
    else
        vol_message("volume: the volume file is not this bridge's version");
    const struct VolumeRecord *records = (const struct VolumeRecord *)(data + sizeof(*header));
    for (u32 i = 0; i < count; i++) {
        struct VolumeRecord r = records[i];
        u64 bytes = (u64)r.nx * r.ny * r.nz * 8;
        if (!r.nx || !r.ny || !r.nz || r.nx > 2048 || r.ny > 2048 || r.nz > 2048 || r.size < bytes ||
            r.offset + bytes > size) {
            vol_message("volume: a volume's texels are outside the file");
            count = i;
            break;
        }
        if (gVol.volumes[i].nx != r.nx || gVol.volumes[i].ny != r.ny || gVol.volumes[i].nz != r.nz) {
            vol_release_slot(i);
            struct Texture3DDesc desc = {r.nx, r.ny, r.nz, 1, 10, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0,
                                         0};  // R16G16B16A16_FLOAT
            struct SrvDesc srv = {10, 8, 0, 1, {0}};  // TEXTURE3D
            if (((HRESULT(__stdcall *)(void *, const struct Texture3DDesc *, const void *, void **))VT(
                    device, DEVICE_CREATE_TEXTURE3D))(device, &desc, 0, &gVol.volumes[i].texture) < 0 ||
                ((HRESULT(__stdcall *)(void *, void *, const struct SrvDesc *, void **))VT(
                    device, DEVICE_CREATE_SHADER_RESOURCE_VIEW))(device, gVol.volumes[i].texture, &srv,
                                                                 &gVol.volumes[i].srv) < 0) {
                vol_release_slot(i);
                vol_message("volume: could not create a 3D texture");
                count = i;
                break;
            }
            gVol.volumes[i].nx = r.nx;
            gVol.volumes[i].ny = r.ny;
            gVol.volumes[i].nz = r.nz;
        }
        ((void(__stdcall *)(void *, void *, u32, const void *, const void *, u32, u32))VT(
            context, CONTEXT_UPDATE_SUBRESOURCE))(context, gVol.volumes[i].texture, 0, 0, data + r.offset, r.nx * 8,
                                                  r.nx * r.ny * 8);
        gVol.volumes[i].record = r;
    }
    gVol.count = count;
    UnmapViewOfFile((void *)data);
    CloseHandle(mapping);
    CloseHandle(file);
    if (count == listed && listed)
        vol_message("");
}

static void vol_draw(void *context) {
    vol_lock();
    void *rtv = gVol.rtv;
    gVol.rtv = 0;
    vol_unlock();
    if (!rtv)
        return;
    void *device = 0;
    ((void(__stdcall *)(void *, void **))VT(context, CONTEXT_GET_DEVICE))(context, &device);
    int ready = device && (gVol.state || vol_setup(device));
    u32 seq = gVol.want_seq;
    if (ready && seq != gVol.uploaded_seq) {
        vol_upload(context, device);
        __atomic_store_n(&gVol.uploaded_seq, seq, __ATOMIC_RELEASE);  // a bad file isn't retried: the add-on sends anew
    }
    if (device)
        RELEASE(device);
    void *resource = 0;
    struct TextureDesc target;
    ((void(__stdcall *)(void *, void **))VT(rtv, VIEW_GET_RESOURCE))(rtv, &resource);
    ready = ready && dx_texture(resource, &target) && gVol.count && gVol.depth_w == target.width &&
            gVol.depth_h == target.height;
    if (resource)
        RELEASE(resource);
    if (!ready) {
        RELEASE(rtv);
        return;
    }
    if (!gVol.drawn)
        dx_log_counts("volume: first draw into ", target.width, " x ", target.height, ", volumes ", gVol.count);

    struct VolumeConstants c;
    u32 camera;
    do {
        camera = __atomic_load_n(&gVol.camera_seq, __ATOMIC_ACQUIRE);
        memcpy(c.eye, gVol.origin, 12);
        c.view[0] = gVol.angles[0] * 0.017453292f;
        c.view[1] = gVol.angles[1] * 0.017453292f;
        c.view[2] = gVol.angles[2] * 0.017453292f;
        c.view[3] = gVol.fov;  // degrees here; the tangent below
    } while ((camera & 1) || camera != __atomic_load_n(&gVol.camera_seq, __ATOMIC_ACQUIRE));
    c.eye[3] = gVol.near_z;
    // tan(x/2) for the horizontal fov: no libm here, so a few Newton-free terms of sin/cos over [0, pi/2)
    float half = c.view[3] * 0.008726646f, h2 = half * half;
    float s = half * (1 - h2 / 6 * (1 - h2 / 20 * (1 - h2 / 42 * (1 - h2 / 72))));
    float co = 1 - h2 / 2 * (1 - h2 / 12 * (1 - h2 / 30 * (1 - h2 / 56 * (1 - h2 / 90))));
    c.view[3] = s / co;
    c.screen[0] = (float)target.width;
    c.screen[1] = (float)target.height;
    c.screen[2] = c.view[3] * (float)target.height / (float)target.width;

    typedef void(__stdcall * Swap)(void *, void *, void **);
    void *previous = 0;
    ((Swap)VT(context, CONTEXT1_SWAP_DEVICE_CONTEXT_STATE))(context, gVol.state, &previous);
    struct Viewport viewport = {0, 0, (float)target.width, (float)target.height, 0, 1};
    float factor[4] = {0};
    void *null_views[2] = {0, 0};
    typedef void(__stdcall * SetViews)(void *, u32, u32, void *const *);
    ((void(__stdcall *)(void *, u32))VT(context, CONTEXT_IA_SET_PRIMITIVE_TOPOLOGY))(context, 4);
    ((void(__stdcall *)(void *, void *, void *, u32))VT(context, CONTEXT_VS_SET_SHADER))(context, gVol.vs, 0, 0);
    ((void(__stdcall *)(void *, void *, void *, u32))VT(context, CONTEXT_PS_SET_SHADER))(context, gVol.ps, 0, 0);
    ((SetViews)VT(context, CONTEXT_PS_SET_SAMPLERS))(context, 0, 1, &gVol.sampler);
    ((SetViews)VT(context, CONTEXT_PS_SET_CONSTANT_BUFFERS))(context, 0, 1, &gVol.constants);
    ((void(__stdcall *)(void *, u32, void **, void *))VT(context, CONTEXT_OM_SET_RENDER_TARGETS))(context, 1, &rtv, 0);
    ((void(__stdcall *)(void *, void *, const float *, u32))VT(context, CONTEXT_OM_SET_BLEND_STATE))(
        context, gVol.blend, factor, 0xffffffff);
    ((void(__stdcall *)(void *, void *, u32))VT(context, CONTEXT_OM_SET_DEPTH_STENCIL_STATE))(context,
                                                                                              gVol.depth_state, 0);
    ((void(__stdcall *)(void *, void *))VT(context, CONTEXT_RS_SET_STATE))(context, gVol.raster);
    ((void(__stdcall *)(void *, u32, const struct Viewport *))VT(context, CONTEXT_RS_SET_VIEWPORTS))(context, 1,
                                                                                                  &viewport);
    for (u32 i = 0; i < gVol.count; i++) {
        const struct VolumeRecord *r = &gVol.volumes[i].record;
        memcpy(c.box, r->box, sizeof(c.box));
        c.screen[3] = r->step;
        c.march[0] = r->max_steps;
        c.march[1] = c.march[2] = c.march[3] = 0;
        void *views[2] = {gVol.depth_srv, gVol.volumes[i].srv};
        ((void(__stdcall *)(void *, void *, u32, const void *, const void *, u32, u32))VT(
            context, CONTEXT_UPDATE_SUBRESOURCE))(context, gVol.constants, 0, 0, &c, 0, 0);
        ((SetViews)VT(context, CONTEXT_PS_SET_SHADER_RESOURCES))(context, 0, 2, views);
        ((void(__stdcall *)(void *, u32, u32))VT(context, CONTEXT_DRAW))(context, 3, 0);
    }
    // our state object keeps no hold on this frame's views
    ((SetViews)VT(context, CONTEXT_PS_SET_SHADER_RESOURCES))(context, 0, 2, null_views);
    ((void(__stdcall *)(void *, u32, void **, void *))VT(context, CONTEXT_OM_SET_RENDER_TARGETS))(context, 0, 0, 0);
    ((Swap)VT(context, CONTEXT1_SWAP_DEVICE_CONTEXT_STATE))(context, previous, 0);
    if (previous)
        RELEASE(previous);
    RELEASE(rtv);
    gVol.drawn++;
}

static void vol_log_view(const char *what, void *view, u32 count, u32 depth) {
    struct TextureDesc desc;
    void *texture = 0;
    ((void(__stdcall *)(void *, void **))VT(view, VIEW_GET_RESOURCE))(view, &texture);
    int known = dx_texture(texture, &desc);
    if (texture)
        RELEASE(texture);
    char line[40];
    u32 n = 0;
    for (const char *t = "volume probe: "; *t; t++)
        line[n++] = *t;
    for (; *what && n < sizeof(line) - 1; what++)
        line[n++] = *what;
    line[n] = 0;
    dx_log_counts(line, texture == gVol.scene ? 0 : known ? desc.format : 1, ", width (0 scene colour) ",
                  texture == gVol.scene ? 0 : known ? desc.width : 0, ", count/slot + depth*100 ", count + depth * 100);
}

static int vol_probing(void) {
    return gVol.mode == VOL_PROBE && gVol.probe == 1 && gVol.scene;
}

// Game threads, after a copy out of source: the scene depth into our readable copy.
static void vol_depth_copied(void *context, void *source) {
    if (!gVol.mode || gVol.failed)
        return;
    struct TextureDesc desc;
    if (!dx_scene_depth(source, &desc))
        return;
    void *device = 0;
    ((void(__stdcall *)(void *, void **))VT(context, CONTEXT_GET_DEVICE))(context, &device);
    if (device && (gVol.state || vol_setup(device)))
        vol_depth(context, device, source, &desc);
    if (device)
        RELEASE(device);
    if (vol_probing())
        log_line("volume probe: scene depth copied");
}

// Game threads, before the game clears a render target view.
static void vol_scene_clear(void *context, void *view) {
    if (!gVol.mode || !view)
        return;
    if (!dx_scene_colour(context, view, 0)) {
        if (gVol.phase == 1)
            gVol.phase = 2;
        if (vol_probing())
            vol_log_view("clear, format ", view, 1, 0);
        return;
    }
    gVol.phase = 0;
    gVol.drawn_now = 0;
    void *texture = 0;
    ((void(__stdcall *)(void *, void **))VT(view, VIEW_GET_RESOURCE))(view, &texture);
    if (texture)
        RELEASE(texture);
    gVol.scene = texture;
    ((u32(__stdcall *)(void *))VT(view, COM_ADD_REF))(view);
    vol_lock();
    void *old = gVol.rtv;
    gVol.rtv = view;
    vol_unlock();
    if (old)
        RELEASE(old);
    if (vol_probing())
        log_line("volume probe: scene clear");
}

// Game threads, before the game binds shader inputs. The scene colour is read twice a frame: the forward pass's
// refraction copy (translucents still to come), then post processing, after clears of its own targets. Our draw
// goes right before post processing's first read.
static void vol_scene_read(void *context, u32 stage, u32 count, void *const *views) {
    if (!gVol.mode || !gVol.scene || gVol.drawn_now || !views)
        return;
    for (u32 i = 0; i < count && i < 128; i++) {
        if (!views[i])
            continue;
        void *texture = 0;
        ((void(__stdcall *)(void *, void **))VT(views[i], VIEW_GET_RESOURCE))(views[i], &texture);
        if (texture)
            RELEASE(texture);
        if (texture != gVol.scene)
            continue;
        if (vol_probing())
            vol_log_view(stage ? "CS read, format " : "PS read, format ", views[i], i, 0);
        if (gVol.phase < 2) {
            gVol.phase = 1;
            return;
        }
        if (gVol.mode != VOL_DRAW)
            return;
        gVol.drawn_now = 1;
        if (gVol.depth)
            vol_draw(context);
        return;
    }
}

// Game threads, before the game binds render targets (probe only).
static void vol_targets(u32 count, void *const *views, void *depth) {
    if (!vol_probing() || !views)
        return;
    for (u32 i = 0; i < count && i < 8; i++)
        if (views[i])
            vol_log_view("bind, format ", views[i], count, depth != 0);
}

// Render thread, each present.
static void vol_present(void) {
    if (gVol.mode == VOL_PROBE && gVol.probe < 2 && gVol.scene)
        gVol.probe++;
    gVol.frames_drawn += gVol.drawn_now;
    gVol.drawn_now = 0;
    gVol.scene = 0;
}
