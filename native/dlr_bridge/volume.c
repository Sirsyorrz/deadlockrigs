// Volumes drawn into the game's frame (D3D11): for now a test fog by distance over the HDR scene colour, after the
// translucents and particles and before post processing (bloom, tonemap). Included by capture_dx11.c.
//
// Our draw runs inside the game's own command stream, so it runs under a state object of its own
// (ID3D11DeviceContext1::SwapDeviceContextState): the game's bindings come back untouched.

#define DEVICE_CREATE_SHADER_RESOURCE_VIEW 7
#define DEVICE_CREATE_VERTEX_SHADER 12
#define DEVICE_CREATE_PIXEL_SHADER 15
#define DEVICE_CREATE_BLEND_STATE 20
#define DEVICE_CREATE_DEPTH_STENCIL_STATE 21
#define DEVICE_CREATE_RASTERIZER_STATE 22
#define DEVICE1_CREATE_DEVICE_CONTEXT_STATE 47
#define CONTEXT_GET_DEVICE 3
#define CONTEXT_PS_SET_CONSTANT_BUFFERS 16
#define CONTEXT_PS_SET_SHADER 9
#define CONTEXT_VS_SET_SHADER 11
#define CONTEXT_DRAW 13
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

static const char kVolumeShader[] =
    "Texture2D<float> depth : register(t0);\n"
    "cbuffer Params : register(b0) { float4 colour; float4 shape; };\n"
    "float4 vs(uint id : SV_VertexID) : SV_Position {\n"
    "    float2 uv = float2((id << 1) & 2, id & 2);\n"
    "    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);\n"
    "}\n"
    "float4 ps(float4 pos : SV_Position) : SV_Target {\n"
    "    float d = depth.Load(int3(pos.xy, 0));\n"
    "    float z = shape.x / max(d, 1e-7);\n"  // reversed infinite Z (near shape.x), game units
    "    float t = 1 - exp(-max(z - shape.y, 0) / shape.z);\n"
    "    return float4(colour.rgb, t * colour.a);\n"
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
struct SrvDesc {
    u32 format, dimension, most_detailed_mip, mips, pad[2];
};
struct Viewport {
    float x, y, w, h, min_depth, max_depth;
};

#define VOL_DRAW 1
#define VOL_PROBE 2  // log one frame's clears, binds, reads and depth copies of the scene colour

static struct {
    volatile u32 mode;  // VOL_*
    u32 probe;          // VOL_PROBE: frames seen (the second one is logged)
    void *scene;        // this frame's HDR scene colour texture (compared only, held through rtv)
    // the frame so far: 1 the scene colour was read (the forward pass's refraction copy), 2 a clear since (post
    // processing started)
    u32 phase;
    u32 drawn_now, frames_drawn;
    float params[8];  // colour rgb + opacity, near, start distance, falloff distance, unused
    void *params_buffer;
    volatile u32 lock;
    void *rtv;  // the HDR scene colour of this frame's scene clear, referenced
    u32 drawn, failed;
    void *vs, *ps, *blend, *depth_state, *raster, *state;
    void *depth, *depth_srv;
    u32 depth_w, depth_h, depth_format;
    char message[64];
} gVol = {.params = {0.15f, 0.01f, 0.15f, 1, 7, 100, 800, 0}};

static void vol_fail(const char *text) {
    gVol.failed = 1;
    u32 i = 0;
    for (; text[i] && i < sizeof(gVol.message) - 1; i++)
        gVol.message[i] = text[i];
    gVol.message[i] = 0;
    log_line(text);
}

static void vol_lock(void) {
    while (__atomic_exchange_n(&gVol.lock, 1, __ATOMIC_ACQUIRE))
        ;
}

static void vol_unlock(void) {
    __atomic_store_n(&gVol.lock, 0, __ATOMIC_RELEASE);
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
    blend.targets[0] = (struct BlendTarget){1, 5, 6, 1, 1, 2, 1, 0x7, {0}};  // SRC_ALPHA, INV_SRC_ALPHA, keep alpha
    struct DepthStencilDesc depth = {0, 0, 8, 0, 0xff, 0xff, {0}, {1, 1, 1, 8}, {1, 1, 1, 8}};
    struct RasterizerDesc raster = {3, 1, 0, 0, 0, 0, 1, 0, 0, 0};
    typedef HRESULT(__stdcall * CreateState)(void *, const void *, void **);
    ok = ((CreateState)VT(device, DEVICE_CREATE_BLEND_STATE))(device, &blend, &gVol.blend) >= 0 &&
         ((CreateState)VT(device, DEVICE_CREATE_DEPTH_STENCIL_STATE))(device, &depth, &gVol.depth_state) >= 0 &&
         ((CreateState)VT(device, DEVICE_CREATE_RASTERIZER_STATE))(device, &raster, &gVol.raster) >= 0;
    if (!ok)
        return vol_fail("volume: could not create the draw states"), 0;

    struct BufferDesc params = {sizeof(gVol.params), D3D11_USAGE_DEFAULT, 4, 0, 0, 0};  // BIND_CONSTANT_BUFFER
    if (((DxCreateBuffer)VT(device, DEVICE_CREATE_BUFFER))(device, &params, 0, &gVol.params_buffer) < 0)
        return vol_fail("volume: could not create the parameter buffer"), 0;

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
    if (device)
        RELEASE(device);
    void *resource = 0;
    struct TextureDesc target;
    ((void(__stdcall *)(void *, void **))VT(rtv, VIEW_GET_RESOURCE))(rtv, &resource);
    ready = ready && dx_texture(resource, &target);
    if (resource)
        RELEASE(resource);
    if (!ready) {
        RELEASE(rtv);
        return;
    }
    if (!gVol.drawn)
        dx_log_counts("volume: first draw into ", target.width, " x ", target.height, ", format ", target.format);
    typedef void(__stdcall * Swap)(void *, void *, void **);
    void *previous = 0;
    ((Swap)VT(context, CONTEXT1_SWAP_DEVICE_CONTEXT_STATE))(context, gVol.state, &previous);
    struct Viewport viewport = {0, 0, (float)target.width, (float)target.height, 0, 1};
    float factor[4] = {0};
    void *null_view = 0;
    ((void(__stdcall *)(void *, u32))VT(context, CONTEXT_IA_SET_PRIMITIVE_TOPOLOGY))(context, 4);
    ((void(__stdcall *)(void *, void *, void *, u32))VT(context, CONTEXT_VS_SET_SHADER))(context, gVol.vs, 0, 0);
    ((void(__stdcall *)(void *, void *, void *, u32))VT(context, CONTEXT_PS_SET_SHADER))(context, gVol.ps, 0, 0);
    ((void(__stdcall *)(void *, u32, u32, void **))VT(context, CONTEXT_PS_SET_SHADER_RESOURCES))(context, 0, 1,
                                                                                                &gVol.depth_srv);
    float params[8];
    memcpy(params, gVol.params, sizeof(params));
    ((void(__stdcall *)(void *, void *, u32, const void *, const void *, u32, u32))VT(
        context, CONTEXT_UPDATE_SUBRESOURCE))(context, gVol.params_buffer, 0, 0, params, 0, 0);
    ((void(__stdcall *)(void *, u32, u32, void **))VT(context, CONTEXT_PS_SET_CONSTANT_BUFFERS))(context, 0, 1,
                                                                                                &gVol.params_buffer);
    ((void(__stdcall *)(void *, u32, void **, void *))VT(context, CONTEXT_OM_SET_RENDER_TARGETS))(context, 1, &rtv, 0);
    ((void(__stdcall *)(void *, void *, const float *, u32))VT(context, CONTEXT_OM_SET_BLEND_STATE))(
        context, gVol.blend, factor, 0xffffffff);
    ((void(__stdcall *)(void *, void *, u32))VT(context, CONTEXT_OM_SET_DEPTH_STENCIL_STATE))(context,
                                                                                              gVol.depth_state, 0);
    ((void(__stdcall *)(void *, void *))VT(context, CONTEXT_RS_SET_STATE))(context, gVol.raster);
    ((void(__stdcall *)(void *, u32, const struct Viewport *))VT(context, CONTEXT_RS_SET_VIEWPORTS))(context, 1,
                                                                                                  &viewport);
    ((void(__stdcall *)(void *, u32, u32))VT(context, CONTEXT_DRAW))(context, 3, 0);
    // our state object keeps no hold on this frame's views
    ((void(__stdcall *)(void *, u32, u32, void **))VT(context, CONTEXT_PS_SET_SHADER_RESOURCES))(context, 0, 1,
                                                                                                &null_view);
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
