// Frame capture for the D3D11 renderer (Deadlock's default on Windows, -dx11 under Proton): IDXGISwapChain::Present
// and Present1 are swapped in the swapchain class's vtable, found through a throwaway device and swapchain on a
// hidden window. In the present, before the original, the back buffer is copied into a staging texture; it is
// mapped (without waiting) a present or more later on the render thread, and the reader thread copies it into the
// shared file. Included by capture.c.
//
// Scene depth and the forced scene clear (capture.c's protocols, render layers and the Z/Mist/Cryptomatte passes):
// the device context's copy and clear calls are hooked. The game's immediate context is pointed at a table of our own
// (dx_reroute); deferred context classes get their vtable entries swapped.
//
// Live vertices (verts.c's protocol): ID3D11Device::CreateBuffer is swapped in the device class's vtable to list
// every vertex/shader-resource buffer (immutable ones are made default so they can be written), the buffer class's
// Release to drop freed ones; writes are UpdateSubresource calls on the immediate context in the present (the
// game's render thread), reads a copy into a staging buffer mapped there.

typedef i32 HRESULT;
typedef struct {
    u32 a;
    u16 b, c;
    u8 d[8];
} GUID;

static const GUID kIID_ID3D11Device = {0xdb6f6ddb, 0xac77, 0x4e88, {0x82, 0x53, 0x81, 0x9d, 0xf9, 0xbb, 0xf1, 0x40}};
static const GUID kIID_ID3D11Texture2D = {0x6f15aaf2, 0xd208, 0x4e89, {0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c}};
static const GUID kIID_IDXGISwapChain1 = {0x790a45f7, 0x0d42, 0x4876, {0x98, 0x3a, 0x0a, 0x55, 0xcf, 0xe6, 0xf4, 0xaa}};

// vtable slots
#define COM_RELEASE 2
#define SWAPCHAIN_GET_DEVICE 7
#define SWAPCHAIN_PRESENT 8
#define SWAPCHAIN_GET_BUFFER 9
#define SWAPCHAIN_GET_DESC 12
#define SWAPCHAIN_PRESENT1 22
#define SWAPCHAIN_RESIZE_BUFFERS 13
#define SWAPCHAIN_RESIZE_TARGET 14
#define DEVICE_CREATE_BUFFER 3
#define DEVICE_CREATE_TEXTURE2D 5
#define DEVICE_GET_IMMEDIATE_CONTEXT 40
#define TEXTURE2D_GET_DESC 10
#define CONTEXT_MAP 14
#define CONTEXT_UNMAP 15
#define CONTEXT_COPY_SUBRESOURCE_REGION 46
#define CONTEXT_COPY_RESOURCE 47
#define CONTEXT_UPDATE_SUBRESOURCE 48
#define CONTEXT_CLEAR_RENDER_TARGET_VIEW 50
#define CONTEXT_PS_SET_SHADER_RESOURCES 8
#define CONTEXT_CS_SET_SHADER_RESOURCES 67
#define CONTEXT_OM_SET_RENDER_TARGETS 33
#define CONTEXT_OM_GET_RENDER_TARGETS 89
#define DEVICE_CREATE_DEFERRED_CONTEXT 27
#define VIEW_GET_RESOURCE 7
#define RESOURCE_GET_TYPE 7
#define COM_ADD_REF 1

#define DXGI_PRESENT_TEST 1u
#define D3D11_USAGE_STAGING 3u
#define D3D11_CPU_ACCESS_READ 0x20000u
#define D3D11_MAP_READ 1u
#define D3D11_MAP_FLAG_DO_NOT_WAIT 0x100000u

struct TextureDesc {
    u32 width, height, mips, array, format, samples, quality, usage, bind, cpu_access, misc;
};
struct MappedSubresource {
    void *data;
    u32 row_pitch, depth_pitch;
};
struct SwapChainDesc {
    u32 width, height, refresh_num, refresh_den, format, scanline, scaling;
    u32 samples, quality;
    u32 usage, buffer_count;
    HANDLE window;
    BOOL windowed;
    u32 swap_effect, flags;
};

typedef HRESULT(__stdcall *DxPresent)(void *, u32, u32);
typedef HRESULT(__stdcall *DxPresent1)(void *, u32, u32, const void *);
typedef HRESULT(__stdcall *ResizeBuffersFn)(void *, u32, u32, u32, u32, u32);
static ResizeBuffersFn gResizeBuffers;  // resolution.c
static HRESULT __stdcall resize_buffers_hook(void *, u32, u32, u32, u32, u32);
static ResizeBuffersFn gResizeBuffersRuntime;  // dxgi's own: for calls that come back around through the vtable
typedef HRESULT(__stdcall *ResizeTargetFn)(void *, const u32 *);
static ResizeTargetFn gResizeTarget, gResizeTargetRuntime;  // resolution.c
static HRESULT __stdcall resize_target_hook(void *, const u32 *);
static void res_present(void *swapchain);  // resolution.c
typedef HRESULT(__stdcall *DxCreateDeviceAndSwapChain)(void *, u32, HANDLE, u32, const u32 *, u32, u32,
                                                        const struct SwapChainDesc *, void **, void **, u32 *, void **);
typedef HANDLE(__stdcall *CreateWindowExWFn)(DWORD, const WCHAR *, const WCHAR *, DWORD, int, int, int, int, HANDLE,
                                             HANDLE, HANDLE, void *);
typedef BOOL(__stdcall *DestroyWindowFn)(HANDLE);

IMPORT DWORD WINAPI GetCurrentThreadId(void);

struct BufferDesc {
    u32 size, usage, bind, cpu_access, misc, stride;
};
struct Box {
    u32 left, top, front, right, bottom, back;
};
typedef HRESULT(__stdcall *DxCreateBuffer)(void *, const struct BufferDesc *, const void *, void **);
typedef u32(__stdcall *DxRelease)(void *);

#define D3D11_USAGE_DEFAULT 0u
#define D3D11_USAGE_IMMUTABLE 1u
#define D3D11_BIND_VERTEX_BUFFER 1u
#define D3D11_BIND_SHADER_RESOURCE 8u
#define DX_VTABLES 4

// Hooked vtables and their originals: the game's device and buffers are expected to share the probe's classes, but
// any other class seen is hooked too.
static struct {
    struct {
        void **vtable;
        void *original;
    } create[DX_VTABLES], release[DX_VTABLES];
    u32 creates, releases;
    volatile u32 listing;  // set by the add-on's hook request: only buffers made after it are listed, like Vulkan
    volatile u32 owner;  // thread holding gVerts.lock inside a Release (it may release more buffers)
    void *staging;       // 4 KB readback buffer
    u8 small[4096];
    // op 6's bytes, copied out of the add-on's file when asked: a write that times out lands later, by when the
    // add-on may have rewritten or remade the file
    u8 *held;
    u64 held_size;
} gDxV;

static struct {
    DxPresent present;
    DxPresent1 present1;
    void *device, *context;
    volatile u32 inside;  // the original Present may call Present1 through the same vtable
    volatile u32 failed;
    // dxgi's own Present/Present1, for calls that come back around through the vtable while ours runs on that thread
    // (an overlay hooked before us that hooks again on top: see resize_buffers_hook)
    DxPresent present_runtime;
    DxPresent1 present1_runtime;
    volatile DWORD present_thread;
} gDx;

#define VT(object, slot) ((*(void ***)(object))[slot])
#define RELEASE(object) ((u32(__stdcall *)(void *))VT(object, COM_RELEASE))(object)

// The shared file's format numbers are Vulkan's (what Blender reads).
static u32 vk_format(u32 dxgi) {
    switch (dxgi) {
    case 87:  // B8G8R8A8_UNORM
    case 90:  // B8G8R8A8_TYPELESS
        return 44;
    case 91:  // B8G8R8A8_UNORM_SRGB
        return 50;
    case 28:  // R8G8B8A8_UNORM
    case 27:  // R8G8B8A8_TYPELESS
        return 37;
    case 29:  // R8G8B8A8_UNORM_SRGB
        return 43;
    case 24:  // R10G10B10A2_UNORM
        return 64;
    case 10:  // R16G16B16A16_FLOAT
        return 97;
    }
    return 0;
}

// A readback ring: the main view's (gCap.ring) or view B's (twoview.c).
struct DxRing {
    struct CaptureSlot *slots;
    u32 width, height, dxgi_format;
};
static struct DxRing gDxMain = {gCap.ring};
static struct DxRing gDxB = {gTwoCap.ring};
static struct DxRing *const kDxRings[] = {&gDxMain, &gDxB};

// Ring slot states (render thread unless noted): 0 free, 1 copy issued, 2 mapped (the reader thread takes it),
// 3 reader publishing, 4 published (unmap), 5 being dropped. 2 -> 3 and 2 -> 5 are compare-exchanges: the reader
// must never copy out of a staging texture the render thread is unmapping (a frame size change mid-copy crashed).
// 0 when a slot is the reader's right now; dropped slots stay dropped, the caller tries again on a later present.
static int dx_drop_staging(struct DxRing *r) {
    for (int i = 0; i < RING; i++) {
        struct CaptureSlot *slot = &r->slots[i];
        u32 mapped = 2;
        if (!__atomic_compare_exchange_n(&slot->state, &mapped, 5, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE) &&
            mapped == 3)
            return 0;
        if (mapped == 2 || mapped == 4)
            ((void(__stdcall *)(void *, void *, u32))VT(gDx.context, CONTEXT_UNMAP))(gDx.context, slot->staging, 0);
        if (slot->staging)
            RELEASE(slot->staging);
        slot->staging = 0;
        __atomic_store_n(&slot->state, 0, __ATOMIC_RELEASE);
    }
    return 1;
}

static int dx_busy(const struct DxRing *r) {
    for (int i = 0; i < RING; i++)
        if (__atomic_load_n(&r->slots[i].state, __ATOMIC_ACQUIRE) == 3)
            return 1;
    return 0;
}

static void dx_reset(void) {
    while (dx_busy(&gDxMain) || dx_busy(&gDxB))
        Sleep(1);
    if (gDxV.staging)
        RELEASE(gDxV.staging);
    gDxV.staging = 0;
    if (gDx.context) {
        while (!dx_drop_staging(&gDxMain) || !dx_drop_staging(&gDxB))
            Sleep(1);
        RELEASE(gDx.context);
    }
    if (gDx.device)
        RELEASE(gDx.device);
    gDx.context = gDx.device = 0;
    gDxMain.width = gDxMain.height = gDxMain.dxgi_format = 0;
    gDxB.width = gDxB.height = gDxB.dxgi_format = 0;
}

static void dx_advance(struct DxRing *r) {
    void *context = gDx.context;
    for (int i = 0; i < RING; i++) {
        struct CaptureSlot *slot = &r->slots[i];
        u32 state = __atomic_load_n(&slot->state, __ATOMIC_ACQUIRE);
        if (state == 4) {
            ((void(__stdcall *)(void *, void *, u32))VT(context, CONTEXT_UNMAP))(context, slot->staging, 0);
            __atomic_store_n(&slot->state, 0, __ATOMIC_RELEASE);
        } else if (state == 1 && slot->present < gCap.presents) {
            struct MappedSubresource mapped;
            HRESULT hr = ((HRESULT(__stdcall *)(void *, void *, u32, u32, u32, struct MappedSubresource *))VT(
                context, CONTEXT_MAP))(context, slot->staging, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
            if (hr >= 0) {
                slot->mapped = mapped.data;
                slot->pitch = mapped.row_pitch;
                __atomic_store_n(&slot->state, 2, __ATOMIC_RELEASE);
            }
        }
    }
}

static void dx_hook_create(void **vtable);
static void dx_hook_scene(void *device, void *immediate, int probe);

// The game's device and immediate context, from the swapchain being presented. 0: none.
static int dx_bind(void *swapchain) {
    void *device = 0;
    if (((HRESULT(__stdcall *)(void *, const GUID *, void **))VT(swapchain, SWAPCHAIN_GET_DEVICE))(
            swapchain, &kIID_ID3D11Device, &device) < 0 || !device) {
        cap_fail("the game's swapchain has no D3D11 device");
        return 0;
    }
    if (device != gDx.device) {
        dx_reset();
        gDx.device = device;
        dx_hook_create(*(void ***)device);  // normally the probe's class, already hooked
        ((void(__stdcall *)(void *, void **))VT(device, DEVICE_GET_IMMEDIATE_CONTEXT))(device, &gDx.context);
        if (!gDx.context) {
            cap_fail("no D3D11 immediate context");
            return 0;
        }
        dx_hook_scene(device, gDx.context, 0);
    } else {
        RELEASE(device);
    }
    return gDx.context != 0;
}

// Copies the swapchain's back buffer into a free slot of the ring; the slot index, or -1.
static int dx_capture(struct DxRing *r, void *swapchain) {
    if (!dx_bind(swapchain))
        return -1;
    dx_advance(r);
    void *back = 0;
    if (((HRESULT(__stdcall *)(void *, u32, const GUID *, void **))VT(swapchain, SWAPCHAIN_GET_BUFFER))(
            swapchain, 0, &kIID_ID3D11Texture2D, &back) < 0 || !back) {
        cap_fail("could not get the back buffer");
        return -1;
    }
    struct TextureDesc desc;
    ((void(__stdcall *)(void *, struct TextureDesc *))VT(back, TEXTURE2D_GET_DESC))(back, &desc);
    u32 format = vk_format(desc.format);
    if (!format || desc.samples != 1) {
        cap_fail(desc.samples != 1 ? "multisampled back buffer" : "unsupported back buffer format");
        RELEASE(back);
        return -1;
    }
    if (desc.width != r->width || desc.height != r->height || desc.format != r->dxgi_format) {
        if (!dx_drop_staging(r)) {
            RELEASE(back);
            return -1;
        }
        r->width = desc.width;
        r->height = desc.height;
        r->dxgi_format = desc.format;
    }
    int index = -1;
    for (int i = 0; i < RING && index < 0; i++)
        if (__atomic_load_n(&r->slots[i].state, __ATOMIC_ACQUIRE) == 0)
            index = i;
    if (index < 0) {
        RELEASE(back);
        return -1;  // Blender's side is behind: skip this frame
    }
    struct CaptureSlot *slot = &r->slots[index];
    if (!slot->staging) {
        struct TextureDesc staging = desc;
        staging.mips = staging.array = 1;
        staging.quality = 0;
        staging.usage = D3D11_USAGE_STAGING;
        staging.bind = staging.misc = 0;
        staging.cpu_access = D3D11_CPU_ACCESS_READ;
        if (((HRESULT(__stdcall *)(void *, const struct TextureDesc *, const void *, void **))VT(
                gDx.device, DEVICE_CREATE_TEXTURE2D))(gDx.device, &staging, 0, &slot->staging) < 0) {
            slot->staging = 0;
            cap_fail("could not create the D3D11 readback texture");
            RELEASE(back);
            return -1;
        }
    }
    ((void(__stdcall *)(void *, void *, void *))VT(gDx.context, CONTEXT_COPY_RESOURCE))(gDx.context, slot->staging,
                                                                                        back);
    RELEASE(back);
    slot->present = gCap.presents;
    slot->width = desc.width;
    slot->height = desc.height;
    slot->format = format;
    return index;
}

static void dx_capture_main(void *swapchain) {
    int index = dx_capture(&gDxMain, swapchain);
    if (index < 0)
        return;
    tag_slot(index);
    gCap.width = gCap.ring[index].width;
    gCap.height = gCap.ring[index].height;
    gCap.format = gCap.ring[index].format;
    __atomic_store_n(&gCap.ring[index].state, 1, __ATOMIC_RELEASE);
    if (!gCap.copied++)
        gCap.message[0] = 0;
}

static void dx_capture_b(void *swapchain) {
    int index = dx_capture(&gDxB, swapchain);
    if (index < 0)
        return;
    two_tag_slot(&gTwoCap.ring[index]);
    __atomic_store_n(&gTwoCap.ring[index].state, 1, __ATOMIC_RELEASE);
}

static void dx_verts_present(void *swapchain);
static void dx_depth_present(void);
static void dx_keep_routed(void);
static void vol_present(void);

static void dx_present_common(void *swapchain, u32 flags) {
    if (gDx.inside)
        return;
    if (swapchain && swapchain == gTwo.dxgi) {  // view B's, presented by twoview.c: not a frame
        if (!(flags & DXGI_PRESENT_TEST) && gCap.wanted && two_path())
            dx_capture_b(swapchain);
        return;
    }
    count_present();
    vol_present();
    res_present(swapchain);
    dx_keep_routed();
    if ((gDepth.state == 1 || gDepth.state == 2 || gDepth.request != gDepth.done) &&
        (gDx.context || dx_bind(swapchain)))
        dx_depth_present();
    if (__atomic_load_n(&gVerts.pending, __ATOMIC_ACQUIRE) != gVerts.done)
        dx_verts_present(swapchain);
    if (!(flags & DXGI_PRESENT_TEST) && gCap.wanted && gCap.path_set)
        dx_capture_main(swapchain);
}

static HRESULT __stdcall dx_present_hook(void *swapchain, u32 sync, u32 flags);

static int dx_is_swapchain(void *object) {
    uptr vtable = 0, present = 0;
    return gDx.present && safe_read((uptr)object, &vtable, 8) && safe_read(vtable + 8 * SWAPCHAIN_PRESENT, &present, 8) &&
           present == (uptr)&dx_present_hook;
}

static HRESULT __stdcall dx_present_hook(void *swapchain, u32 sync, u32 flags) {
    DWORD me = GetCurrentThreadId();
    if (__atomic_load_n(&gDx.present_thread, __ATOMIC_ACQUIRE) == me)
        return gDx.present_runtime(swapchain, sync, flags);
    dx_present_common(swapchain, flags);
    gDx.inside++;
    __atomic_store_n(&gDx.present_thread, me, __ATOMIC_RELEASE);
    HRESULT hr = gDx.present(swapchain, sync, flags);
    __atomic_store_n(&gDx.present_thread, 0, __ATOMIC_RELEASE);
    gDx.inside--;
    return hr;
}

static HRESULT __stdcall dx_present1_hook(void *swapchain, u32 sync, u32 flags, const void *parameters) {
    DWORD me = GetCurrentThreadId();
    if (__atomic_load_n(&gDx.present_thread, __ATOMIC_ACQUIRE) == me)
        return gDx.present1_runtime(swapchain, sync, flags, parameters);
    dx_present_common(swapchain, flags);
    gDx.inside++;
    __atomic_store_n(&gDx.present_thread, me, __ATOMIC_RELEASE);
    HRESULT hr = gDx.present1(swapchain, sync, flags, parameters);
    __atomic_store_n(&gDx.present_thread, 0, __ATOMIC_RELEASE);
    gDx.inside--;
    return hr;
}

static DWORD WINAPI dx_reader_thread(void *arg) {
    (void)arg;
    for (;;) {
        struct CaptureSlot *slot = 0;
        int b = 0;
        for (int r = 0; r < 2; r++)
            for (int i = 0; i < RING; i++) {
                struct CaptureSlot *s = &kDxRings[r]->slots[i];
                if (__atomic_load_n(&s->state, __ATOMIC_ACQUIRE) == 2 && (!slot || s->present < slot->present)) {
                    slot = s;
                    b = r;
                }
            }
        u32 mapped = 2;
        if (!slot || !__atomic_compare_exchange_n(&slot->state, &mapped, 3, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            Sleep(1);
            continue;
        }
        if (b)
            publish_to(&gTwoCap.out, gTwoCap.path, slot);
        else
            publish_to(&gCap.out, gCap.path, slot);
        __atomic_store_n(&slot->state, 4, __ATOMIC_RELEASE);
    }
}

static int swap_vtable_entry(void **entry, void *hook, void **original) {
    DWORD old;
    if (!VirtualProtect(entry, 8, 0x04, &old))  // PAGE_READWRITE
        return 0;
    *original = *entry;
    __atomic_store_n(entry, hook, __ATOMIC_RELEASE);
    VirtualProtect(entry, 8, old, &old);
    return 1;
}

// The image (base, size) holding address, 0 if none.
static uptr image_of(uptr address, u32 *size) {
    struct {
        u64 base, allocation_base;
        u32 allocation_protect, partition;
        u64 size;
        u32 state, protect, type, pad;
    } info;
    if (!VirtualQuery((const void *)address, &info, sizeof(info)) || info.type != 0x1000000)  // MEM_IMAGE
        return 0;
    uptr base = info.allocation_base;
    if (*(const u16 *)base != 0x5a4d)
        return 0;
    *size = *(const u32 *)(base + *(const u32 *)(base + 0x3c) + 24 + 56);  // SizeOfImage
    return address - base < *size ? base : 0;
}

// The pointer at address as its image's file on disk has it, relocated to where the image is loaded: a vtable entry
// before anything patched it in memory. 0 if it can't be read.
static void *image_disk_pointer(uptr address) {
    u32 size;
    uptr base = image_of(address, &size);
    WCHAR path[520];
    if (!base || !GetModuleFileNameW((HANDLE)base, path, 520))
        return 0;
    HANDLE file = CreateFileW(path, 0x80000000, 7, 0, 3, 0x80, 0);  // GENERIC_READ, share all, OPEN_EXISTING
    if (file == (HANDLE)-1)
        return 0;
    static u8 head[4096];
    struct {
        u64 internal, internal_high;
        u32 offset, offset_high;
        HANDLE event;
    } at = {0};
    DWORD got = 0;
    uptr value = 0;
    u32 rva = (u32)(address - base);
    if (ReadFile(file, head, sizeof(head), &got, &at) && got == sizeof(head)) {
        u32 pe = *(const u32 *)(head + 0x3c);
        u32 sections = pe < 3800 ? *(const u16 *)(head + pe + 6) : 0;
        u32 first = pe + 24 + *(const u16 *)(head + pe + 20);
        u64 preferred = pe < 3800 ? *(const u64 *)(head + pe + 24 + 24) : 0;
        for (u32 i = 0; i < sections && first + 40 * (i + 1) <= sizeof(head); i++) {
            const u8 *s = head + first + 40 * i;
            u32 va = *(const u32 *)(s + 12), raw_size = *(const u32 *)(s + 16), raw = *(const u32 *)(s + 20);
            if (rva < va || rva + 8 > va + raw_size)
                continue;
            at.offset = raw + rva - va;
            u64 stored = 0;
            if (ReadFile(file, &stored, 8, &got, &at) && got == 8 && stored - preferred < size)
                value = base + (stored - preferred);
            break;
        }
    }
    CloseHandle(file);
    return (void *)value;
}

// The runtime's own function in a vtable slot. Another hook already in the slot (an overlay's) is logged; the
// original then comes from the file.
static void *dx_runtime_entry(void **vtable, u32 slot, const char *name) {
    u32 size, entry_size;
    uptr entry = (uptr)vtable[slot], base = image_of((uptr)&vtable[slot], &size);
    if (!base || entry - base < size)
        return (void *)entry;
    WCHAR wide[260];
    char line[200], *p = line;
    for (const char *t = "capture: "; *t; t++)
        *p++ = *t;
    for (const char *t = name; *t; t++)
        *p++ = *t;
    for (const char *t = " was hooked before the bridge, by "; *t; t++)
        *p++ = *t;
    uptr other = image_of(entry, &entry_size);
    DWORD n = other ? GetModuleFileNameW((HANDLE)other, wide, 260) : 0;
    DWORD from = n;
    while (from && wide[from - 1] != '\\' && wide[from - 1] != '/')
        from--;
    for (DWORD i = from; i < n && p < line + sizeof(line) - 2; i++)
        *p++ = wide[i] < 128 ? (char)wide[i] : '?';
    if (!n)
        for (const char *t = "unknown code"; *t; t++)
            *p++ = *t;
    *p = 0;
    log_line(line);
    void *original = image_disk_pointer((uptr)&vtable[slot]);
    if (!original)
        log_line("capture: its original could not be read from the file");
    return original ? original : (void *)entry;
}

// The swapchain class's entries we swapped, so swapchain creation can put dxgi's back for a moment.
//
// The Steam overlay (GameOverlayRenderer64.dll, Windows only: Proton's overlay is a Vulkan layer) hooks a new
// swapchain by detouring the code its vtable entries point to, keeping one trampoline per method. It hooked dxgi's
// functions when the game made its first swapchain, before the bridge loaded. When the game makes a swapchain again
// (render size changes, window or video mode changes) the entries point at our hooks, not in its list of hooked
// code, so it detours our hooks and its trampoline now leads into them: ours -> dxgi (detoured) -> overlay -> ours
// -> ... until the stack runs out (Windows 2026-12-08: stack overflow in gameoverlayrenderer64.dll after the
// remake). So while a swapchain is being made the entries are dxgi's: the overlay finds them already hooked.
static struct {
    void **slot;
    void *hook, *original;
} gSwapHooks[4];
static u32 gSwapHookCount;
static volatile u32 gSwapCreating;

static int dx_swap_hook(void **slot, void *hook, void **original) {
    if (!swap_vtable_entry(slot, hook, original))
        return 0;
    if (gSwapHookCount < sizeof(gSwapHooks) / sizeof(*gSwapHooks))
        gSwapHooks[gSwapHookCount++] = (typeof(gSwapHooks[0])){slot, hook, *original};
    return 1;
}

static void dx_swap_hooks_set(int ours) {
    for (u32 i = 0; i < gSwapHookCount; i++) {
        DWORD old;
        if (!VirtualProtect(gSwapHooks[i].slot, 8, 0x04, &old))
            continue;
        __atomic_store_n(gSwapHooks[i].slot, ours ? gSwapHooks[i].hook : gSwapHooks[i].original, __ATOMIC_RELEASE);
        VirtualProtect(gSwapHooks[i].slot, 8, old, &old);
    }
}

static void dx_creating(int start) {
    if (start ? __atomic_fetch_add(&gSwapCreating, 1, __ATOMIC_ACQ_REL) == 0
              : __atomic_sub_fetch(&gSwapCreating, 1, __ATOMIC_ACQ_REL) == 0)
        dx_swap_hooks_set(!start);
}

typedef HRESULT(__stdcall *CreateSwapChainFn)(void *, void *, void *, void **);
typedef HRESULT(__stdcall *CreateSwapChainForHwndFn)(void *, void *, HANDLE, const void *, const void *, void *, void **);
typedef HRESULT(__stdcall *CreateSwapChainForCompositionFn)(void *, void *, const void *, void *, void **);
static CreateSwapChainFn gCreateSwapChain;
static CreateSwapChainForHwndFn gCreateSwapChainForHwnd;
static CreateSwapChainForCompositionFn gCreateSwapChainForComposition;

static HRESULT __stdcall dx_create_swapchain_hook(void *factory, void *device, void *desc, void **out) {
    dx_creating(1);
    HRESULT hr = gCreateSwapChain(factory, device, desc, out);
    dx_creating(0);
    return hr;
}

static HRESULT __stdcall create_swapchain_for_hwnd_hook(void *factory, void *device, HANDLE window, const void *desc,
                                                       const void *fullscreen, void *output, void **out) {
    dx_creating(1);
    HRESULT hr = gCreateSwapChainForHwnd(factory, device, window, desc, fullscreen, output, out);
    dx_creating(0);
    return hr;
}

static HRESULT __stdcall create_swapchain_for_composition_hook(void *factory, void *device, const void *desc,
                                                              void *restrict_to, void **out) {
    dx_creating(1);
    HRESULT hr = gCreateSwapChainForComposition(factory, device, desc, restrict_to, out);
    dx_creating(0);
    return hr;
}

static const GUID kIID_IDXGIFactory2 = {0x50c83a1c, 0xe072, 0x4c48, {0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0}};
#define OBJECT_GET_PARENT 6
#define FACTORY_CREATE_SWAPCHAIN 10
#define FACTORY2_CREATE_SWAPCHAIN_FOR_HWND 15
#define FACTORY2_CREATE_SWAPCHAIN_FOR_COMPOSITION 24

// The factory class of the probe swapchain (the game's is the same class).
static void dx_hook_factory(void *swapchain) {
    void *factory = 0;
    if (((HRESULT(__stdcall *)(void *, const GUID *, void **))VT(swapchain, OBJECT_GET_PARENT))(
            swapchain, &kIID_IDXGIFactory2, &factory) < 0 ||
        !factory)
        return log_line("capture: no IDXGIFactory2, swapchain creation not watched");
    void **vtable = *(void ***)factory;
    int ok = swap_vtable_entry(&vtable[FACTORY_CREATE_SWAPCHAIN], (void *)dx_create_swapchain_hook, (void **)&gCreateSwapChain) &&
             swap_vtable_entry(&vtable[FACTORY2_CREATE_SWAPCHAIN_FOR_HWND], (void *)create_swapchain_for_hwnd_hook,
                               (void **)&gCreateSwapChainForHwnd) &&
             swap_vtable_entry(&vtable[FACTORY2_CREATE_SWAPCHAIN_FOR_COMPOSITION],
                               (void *)create_swapchain_for_composition_hook, (void **)&gCreateSwapChainForComposition);
    RELEASE(factory);
    log_line(ok ? "capture: swapchain creation watched" : "capture: could not hook swapchain creation");
}

static void dx_fail(const char *text) {
    cap_fail(text);
    gDx.failed = 1;
}

static int swap_vtable_entry(void **entry, void *hook, void **original);

static void *dx_original(void *object, int release) {
    void **vtable = *(void ***)object;
    u32 count = release ? gDxV.releases : gDxV.creates;
    for (u32 i = 0; i < count; i++)
        if ((release ? gDxV.release[i].vtable : gDxV.create[i].vtable) == vtable)
            return release ? gDxV.release[i].original : gDxV.create[i].original;
    return 0;
}

static u32 __stdcall dx_buffer_release(void *buffer) {
    DxRelease original = (DxRelease)dx_original(buffer, 1);
    // Held across the real Release, so the present can't take a reference to a buffer being freed under it.
    u32 me = GetCurrentThreadId(), mine = __atomic_load_n(&gDxV.owner, __ATOMIC_ACQUIRE) == me;
    if (!mine) {
        verts_lock();
        gDxV.owner = me;
    }
    u32 left = original(buffer);
    if (!left)
        for (u32 i = 0; i < gVerts.count; i++)
            if (gVerts.live[i].handle == (u64)(uptr)buffer) {
                gVerts.live[i] = gVerts.live[--gVerts.count];
                break;
            }
    if (!mine) {
        gDxV.owner = 0;
        verts_unlock();
    }
    return left;
}

static void dx_hook_release(void **vtable) {
    if (gDxV.releases >= DX_VTABLES || vtable[COM_RELEASE] == (void *)dx_buffer_release)
        return;
    gDxV.release[gDxV.releases].vtable = vtable;
    gDxV.release[gDxV.releases].original = vtable[COM_RELEASE];
    __atomic_store_n(&gDxV.releases, gDxV.releases + 1, __ATOMIC_RELEASE);
    void *unused;
    swap_vtable_entry(&vtable[COM_RELEASE], (void *)dx_buffer_release, &unused);
}

static HRESULT __stdcall dx_create_buffer(void *device, const struct BufferDesc *desc, const void *data, void **out) {
    DxCreateBuffer original = (DxCreateBuffer)dx_original(device, 0);
    struct BufferDesc copy;
    int track = __atomic_load_n(&gDxV.listing, __ATOMIC_ACQUIRE) && desc && out && (desc->bind & (D3D11_BIND_VERTEX_BUFFER | D3D11_BIND_SHADER_RESOURCE)) &&
                (desc->usage == D3D11_USAGE_DEFAULT || desc->usage == D3D11_USAGE_IMMUTABLE);
    if (track && desc->usage == D3D11_USAGE_IMMUTABLE) {
        copy = *desc;
        copy.usage = D3D11_USAGE_DEFAULT;
        desc = &copy;
    }
    HRESULT hr = original(device, desc, data, out);
    if (hr < 0 && desc == &copy) {
        copy.usage = D3D11_USAGE_IMMUTABLE;  // the driver refused: the game's buffer as asked, just not written
        track = 0;
        hr = original(device, &copy, data, out);
    }
    if (hr < 0 || !track || !*out)
        return hr;
    void **vtable = *(void ***)*out;
    if (vtable[COM_RELEASE] != (void *)dx_buffer_release) {
        verts_lock();
        dx_hook_release(vtable);
        verts_unlock();
    }
    verts_lock();
    if (gVerts.count < VERT_BUFFERS) {
        gVerts.live[gVerts.count].handle = (u64)(uptr)*out;
        gVerts.live[gVerts.count].size = desc->size;
        gVerts.live[gVerts.count].usage = desc->bind;
        gVerts.live[gVerts.count].bound = 1;
        gVerts.count++;
    } else {
        gVerts.overflow++;
    }
    verts_unlock();
    return hr;
}

static void dx_hook_create(void **vtable) {
    if (gDxV.creates >= DX_VTABLES || vtable[DEVICE_CREATE_BUFFER] == (void *)dx_create_buffer)
        return;
    gDxV.create[gDxV.creates].vtable = vtable;
    gDxV.create[gDxV.creates].original = vtable[DEVICE_CREATE_BUFFER];
    __atomic_store_n(&gDxV.creates, gDxV.creates + 1, __ATOMIC_RELEASE);
    void *unused;
    if (swap_vtable_entry(&vtable[DEVICE_CREATE_BUFFER], (void *)dx_create_buffer, &unused) && gDxV.creates == 1)
        log_line("verts: D3D11 buffer hooks installed");
}

static u32 dx_verts_hooked(void) {
    if (gDxV.creates)
        __atomic_store_n(&gDxV.listing, 1, __ATOMIC_RELEASE);
    return gDxV.creates;
}

// A reference to a listed buffer at least `end` bytes long, taken under the lock (0: gone or too small).
static void *dx_hold(u64 handle, u64 end) {
    void *buffer = 0;
    verts_lock();
    for (u32 i = 0; i < gVerts.count; i++)
        if (gVerts.live[i].handle == handle) {
            if (end <= gVerts.live[i].size) {
                buffer = (void *)(uptr)handle;
                ((u32(__stdcall *)(void *))VT(buffer, COM_ADD_REF))(buffer);
            }
            break;
        }
    verts_unlock();
    return buffer;
}

// Render thread, in the game's present: the writes land before the next frame's work.
static void dx_verts_present(void *swapchain) {
    u32 pending = __atomic_load_n(&gVerts.pending, __ATOMIC_ACQUIRE);
    if (gVerts.op == 0 || !dx_bind(swapchain)) {
        if (!gDx.context)
            verts_fail("no D3D11 context");
        __atomic_store_n(&gVerts.done, pending, __ATOMIC_RELEASE);
        return;
    }
    void *context = gDx.context;
    gVerts.skipped = 0;
    u32 written = 0;
    for (u32 i = 0; i < gVerts.copy_count; i++) {
        u32 offset = gVerts.copies[i].offset, length = gVerts.copies[i].length;
        void *buffer = dx_hold(gVerts.copies[i].target, (u64)offset + length);
        if (!buffer) {
            gVerts.skipped++;
            continue;
        }
        struct Box box = {offset, 0, 0, offset + length, 1, 1};
        if (gVerts.op == 1) {
            const u8 *from = gVerts.copies[i].staging == ~0ull ? gDxV.small : gDxV.held + gVerts.copies[i].staging;
            ((void(__stdcall *)(void *, void *, u32, const struct Box *, const void *, u32, u32))VT(
                context, CONTEXT_UPDATE_SUBRESOURCE))(context, buffer, 0, &box, from, 0, 0);
            written++;
        } else {
            if (!gDxV.staging) {
                struct BufferDesc desc = {sizeof(gDxV.small), D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0, 0};
                if (((HRESULT(__stdcall *)(void *, const struct BufferDesc *, const void *, void **))VT(
                        gDx.device, DEVICE_CREATE_BUFFER))(gDx.device, &desc, 0, &gDxV.staging) < 0)
                    gDxV.staging = 0;
            }
            struct MappedSubresource mapped;
            if (gDxV.staging) {
                ((void(__stdcall *)(void *, void *, u32, u32, u32, u32, void *, u32, const struct Box *))VT(
                    context, CONTEXT_COPY_SUBRESOURCE_REGION))(context, gDxV.staging, 0, 0, 0, 0, buffer, 0, &box);
                if (((HRESULT(__stdcall *)(void *, void *, u32, u32, u32, struct MappedSubresource *))VT(
                        context, CONTEXT_MAP))(context, gDxV.staging, 0, D3D11_MAP_READ, 0, &mapped) >= 0) {
                    memcpy(gDxV.small, mapped.data, length);
                    ((void(__stdcall *)(void *, void *, u32))VT(context, CONTEXT_UNMAP))(context, gDxV.staging, 0);
                    written++;
                } else {
                    verts_fail("could not map the D3D11 readback buffer");
                }
            } else {
                verts_fail("could not create the D3D11 readback buffer");
            }
        }
        RELEASE(buffer);
    }
    if (!written && !gVerts.message[0])
        verts_fail("buffer gone or too small");
    __atomic_store_n(&gVerts.done, pending, __ATOMIC_RELEASE);
}

// verts_request for ops 2, 3 and 6 with the D3D11 renderer: no staging copy, the present reads the file directly.
static int dx_verts_request(u32 op, const u8 *packet, u32 n, u8 *reply) {
    u32 *state = (u32 *)(reply + 4), *length = (u32 *)(reply + 8);
    char *message = (char *)reply + 12;
    if (!gDxV.creates) {
        memcpy(message, "no D3D11 buffer hooks", 22);
        return 12 + 64;
    }
    u32 count = 0;
    if (op == 2 || op == 3) {
        u32 len = op == 2 ? n - 20 : n >= 24 ? *(const u32 *)(packet + 20) : 0;
        if (n < 20 || !len || len > sizeof(gDxV.small)) {
            memcpy(message, "bad length", 11);
            return 12 + 64;
        }
        gVerts.copies[0].target = *(const u64 *)(packet + 8);
        gVerts.copies[0].offset = *(const u32 *)(packet + 16);
        gVerts.copies[0].length = len;
        gVerts.copies[0].staging = ~0ull;
        if (op == 2)
            memcpy(gDxV.small, packet + 20, len);
        count = 1;
    } else if (op == 6 && n >= 12) {
        count = *(const u32 *)(packet + 8);
        if (!count || count > VERT_COPIES || n < 12 + 24 * count) {
            memcpy(message, "bad copy list", 14);
            return 12 + 64;
        }
        u64 total = 0;
        for (u32 i = 0; i < count; i++) {
            const u8 *c = packet + 12 + 24 * i;
            u64 from = *(const u64 *)(c + 16);
            u32 len = *(const u32 *)(c + 12);
            if (!gVerts.view || from + len > gVerts.view_size) {
                memcpy(message, "copy outside the vertex file", 29);
                return 12 + 64;
            }
            total += (len + 15) & ~15u;
        }
        if (total > gDxV.held_size) {
            u64 size = total > 2 * gDxV.held_size ? total : 2 * gDxV.held_size;
            if (gDxV.held)
                VirtualFree(gDxV.held, 0, 0x8000);  // MEM_RELEASE
            gDxV.held = VirtualAlloc(0, size, 0x3000, 0x04);  // MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE
            gDxV.held_size = gDxV.held ? size : 0;
            if (!gDxV.held) {
                memcpy(message, "out of memory for the vertices", 31);
                return 12 + 64;
            }
        }
        u64 at = 0;
        for (u32 i = 0; i < count; i++) {
            const u8 *c = packet + 12 + 24 * i;
            u32 len = *(const u32 *)(c + 12);
            fast_copy(gDxV.held + at, gVerts.view + *(const u64 *)(c + 16), len);
            gVerts.copies[i].target = *(const u64 *)c;
            gVerts.copies[i].offset = *(const u32 *)(c + 8);
            gVerts.copies[i].length = len;
            gVerts.copies[i].staging = at;
            at += (len + 15) & ~15u;
        }
    } else {
        memcpy(message, "refused", 8);
        return 12 + 64;
    }
    gVerts.message[0] = 0;
    gVerts.copy_count = count;
    if (!verts_run(op == 3 ? 2 : 1)) {
        *state = 1;
        memcpy(message, "timed out", 10);
        return 12 + 64;
    }
    *length = gVerts.skipped;
    if (gVerts.message[0]) {
        memcpy(message, gVerts.message, 63);
        return 12 + 64;
    }
    *state = 0;
    if (op == 3) {
        *length = gVerts.copies[0].length;
        memcpy(reply + 12, gDxV.small, *length);
        return 12 + *length;
    }
    return 12 + 64;
}

static void install_dx11(void) {
    gCap.backend = 2;
    HANDLE d3d11 = GetModuleHandleW(L"d3d11.dll");
    HANDLE user32 = GetModuleHandleW(L"user32.dll");
    if (!d3d11)
        d3d11 = LoadLibraryExW(L"d3d11.dll", 0, 0);
    if (!user32)
        user32 = LoadLibraryExW(L"user32.dll", 0, 0);
    DxCreateDeviceAndSwapChain create =
        d3d11 ? (DxCreateDeviceAndSwapChain)GetProcAddress(d3d11, "D3D11CreateDeviceAndSwapChain") : 0;
    CreateWindowExWFn create_window = user32 ? (CreateWindowExWFn)GetProcAddress(user32, "CreateWindowExW") : 0;
    DestroyWindowFn destroy_window = user32 ? (DestroyWindowFn)GetProcAddress(user32, "DestroyWindow") : 0;
    if (!create || !create_window || !destroy_window)
        return dx_fail("D3D11: d3d11/user32 functions missing");
    // A plain STATIC control needs no window class of its own; it is never shown.
    HANDLE window = create_window(0, L"STATIC", L"dlr", 0x00CF0000, 0, 0, 64, 64, 0, 0, 0, 0);
    if (!window)
        return dx_fail("D3D11: could not create the probe window");
    void *swapchain = 0, *device = 0, *context = 0;
    u32 level;
    // Flip model like the game's swapchain; the older blit model where flip is not available.
    struct SwapChainDesc desc = {64, 64, 0, 0, 28, 0, 0, 1, 0, 0x20, 2, window, 1, 4, 0};
    HRESULT hr = create(0, 1, 0, 0, 0, 0, 7, &desc, &swapchain, &device, &level, &context);
    if (hr < 0) {
        desc.buffer_count = 1;
        desc.swap_effect = 0;
        hr = create(0, 1, 0, 0, 0, 0, 7, &desc, &swapchain, &device, &level, &context);
    }
    if (hr < 0 || !swapchain) {
        destroy_window(window);
        return dx_fail("D3D11: could not create the probe swapchain");
    }
    void **vtable = *(void ***)swapchain;
    gDx.present_runtime = (DxPresent)dx_runtime_entry(vtable, SWAPCHAIN_PRESENT, "Present");
    int ok = dx_swap_hook(&vtable[SWAPCHAIN_PRESENT], (void *)dx_present_hook, (void **)&gDx.present);
    gResizeBuffersRuntime = (ResizeBuffersFn)dx_runtime_entry(vtable, SWAPCHAIN_RESIZE_BUFFERS, "ResizeBuffers");
    dx_swap_hook(&vtable[SWAPCHAIN_RESIZE_BUFFERS], (void *)resize_buffers_hook, (void **)&gResizeBuffers);
    gResizeTargetRuntime = (ResizeTargetFn)dx_runtime_entry(vtable, SWAPCHAIN_RESIZE_TARGET, "ResizeTarget");
    dx_swap_hook(&vtable[SWAPCHAIN_RESIZE_TARGET], (void *)resize_target_hook, (void **)&gResizeTarget);
    void *swapchain1 = 0;
    if (ok && ((HRESULT(__stdcall *)(void *, const GUID *, void **))VT(swapchain, 0))(swapchain, &kIID_IDXGISwapChain1,
                                                                                      &swapchain1) >= 0 &&
        swapchain1) {
        void **vtable1 = *(void ***)swapchain1;
        gDx.present1_runtime = (DxPresent1)dx_runtime_entry(vtable1, SWAPCHAIN_PRESENT1, "Present1");
        dx_swap_hook(&vtable1[SWAPCHAIN_PRESENT1], (void *)dx_present1_hook, (void **)&gDx.present1);
        RELEASE(swapchain1);
    }
    if (ok)
        dx_hook_factory(swapchain);
    if (ok && device)
        dx_hook_create(*(void ***)device);
    if (ok && device && context)
        dx_hook_scene(device, context, 1);
    RELEASE(swapchain);
    if (context)
        RELEASE(context);
    if (device)
        RELEASE(device);
    destroy_window(window);
    if (!ok)
        return dx_fail("D3D11: could not hook Present");
    CloseHandle(CreateThread(0, 0, dx_reader_thread, 0, 0, 0));
    log_line(gDx.present1 ? "capture: D3D11 Present and Present1 hooked" : "capture: D3D11 Present hooked");
    cap_fail("D3D11: waiting for the game's present");
}

// Scene depth: the game copies its scene depth (R24G8 / R32G8X24 typeless with stencil, bound as depth-stencil; shadow
// maps have no stencil) mid-frame, CopySubresourceRegion on the immediate context under DXVK (call probe
// 2026-11-27: twice a frame, scratchrendertarget_*_14). While armed every such copy is followed by one
// into a staging texture on the same context, so a deferred context runs it in order with the game's; the GPU's last
// one (the most finished depth) is what stays, as on Vulkan.
#define D3D11_BIND_DEPTH_STENCIL 64u
#define DX_DEPTH_GIVE_UP 120  // presents armed without a scene depth copy

#define DX_CONTEXT_CLASSES 6

static void dx_log_counts(const char *a, u32 x, const char *b, u32 y, const char *c, u32 z);

// Hooked context classes and their originals. The probe device's deferred class is hooked at load; the game's own
// device can have other ones (native d3d11.dll picks the class by device flags and layers, DXVK has one of each), so
// a deferred context of it is checked once it presents, and its immediate context is rerouted then.
//
// Native d3d11.dll keeps the immediate context's dispatch table inside the context and rewrites its entries while
// the game renders (plain and "amortized" method sets, swapped mid-frame), so entries swapped in place there are
// overwritten before they ever run (Windows: "copies seen 0"), and a saved original can be a method whose state is
// gone. A rerouted context points at our table instead: each entry jumps through the runtime's live entry, ours
// call it the same way (live).
struct DxContextClass {
    void **vtable;
    void **live;
    void *copy_region, *copy, *clear_rtv, *ps_srv, *cs_srv, *om_targets;
};

static struct {
    struct DxContextClass classes[DX_CONTEXT_CLASSES];
    volatile u32 count;
    void **routed;  // our table on the game's immediate context
    u32 reroutes, hook_calls;
    void *staging;
    u32 width, height, format, mips;
    u64 armed_at;
    volatile u32 copies, depth_copies;  // seen while armed, for the give-up log line
} gDxD;

typedef void(__stdcall *DxCopyRegion)(void *, void *, u32, u32, u32, u32, void *, u32, const struct Box *);
typedef void(__stdcall *DxCopy)(void *, void *, void *);
typedef void(__stdcall *DxClearView)(void *, void *, const float *);

static const struct DxContextClass *dx_class(void *context) {
    void **vtable = *(void ***)context;
    u32 count = __atomic_load_n(&gDxD.count, __ATOMIC_ACQUIRE);
    for (u32 i = 0; i < count; i++)
        if (gDxD.classes[i].vtable == vtable)
            return &gDxD.classes[i];
    return &gDxD.classes[0];
}

static void *dx_context_original(void *context, u32 slot) {
    const struct DxContextClass *c = dx_class(context);
    if (c->live)
        return __atomic_load_n(&c->live[slot], __ATOMIC_ACQUIRE);
    switch (slot) {
    case CONTEXT_COPY_RESOURCE:
        return c->copy;
    case CONTEXT_COPY_SUBRESOURCE_REGION:
        return c->copy_region;
    case CONTEXT_PS_SET_SHADER_RESOURCES:
        return c->ps_srv;
    case CONTEXT_CS_SET_SHADER_RESOURCES:
        return c->cs_srv;
    case CONTEXT_OM_SET_RENDER_TARGETS:
        return c->om_targets;
    default:
        return c->clear_rtv;
    }
}

static int dx_texture(void *resource, struct TextureDesc *desc) {
    u32 type = 0;
    if (!resource)
        return 0;
    ((void(__stdcall *)(void *, u32 *))VT(resource, RESOURCE_GET_TYPE))(resource, &type);
    if (type != 3)  // D3D11_RESOURCE_DIMENSION_TEXTURE2D
        return 0;
    ((void(__stdcall *)(void *, struct TextureDesc *))VT(resource, TEXTURE2D_GET_DESC))(resource, desc);
    return 1;
}

static int dx_scene_depth(void *resource, struct TextureDesc *desc) {
    return dx_texture(resource, desc) && (desc->bind & D3D11_BIND_DEPTH_STENCIL) && desc->samples == 1 &&
           desc->array == 1 && (desc->format == 44 || desc->format == 45 || desc->format == 19 || desc->format == 20);
}

// Game threads: after a copy out of a resource, while a snapshot is armed.
static void dx_depth_copied(void *context, void *source) {
    u32 state = gDepth.state;
    if (state != 1 && !(state == 2 && gCap.presents == gDepth.recorded_at))
        return;
    struct TextureDesc desc;
    if (state == 1)
        __atomic_fetch_add(&gDxD.copies, 1, __ATOMIC_RELAXED);
    if (!dx_scene_depth(source, &desc))
        return;
    if (state == 1) {
        __atomic_fetch_add(&gDxD.depth_copies, 1, __ATOMIC_RELAXED);
        if (!gDxD.staging || desc.width != gDxD.width || desc.height != gDxD.height || desc.format != gDxD.format ||
            desc.mips != gDxD.mips) {
            if (gDxD.staging)
                RELEASE(gDxD.staging);
            struct TextureDesc staging = desc;
            staging.usage = D3D11_USAGE_STAGING;
            staging.bind = staging.misc = 0;
            staging.cpu_access = D3D11_CPU_ACCESS_READ;
            gDxD.staging = 0;
            if (((HRESULT(__stdcall *)(void *, const struct TextureDesc *, const void *, void **))VT(
                    gDx.device, DEVICE_CREATE_TEXTURE2D))(gDx.device, &staging, 0, &gDxD.staging) < 0) {
                gDxD.staging = 0;
                return depth_fail("could not create the D3D11 depth readback texture");
            }
            gDxD.width = desc.width;
            gDxD.height = desc.height;
            gDxD.format = desc.format;
            gDxD.mips = desc.mips;
        }
        u32 expected = 1;
        if (!__atomic_compare_exchange_n(&gDepth.state, &expected, 2, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            return;
        gDepth.recorded_at = gCap.presents;
        gDepth.width = desc.width;
        gDepth.height = desc.height;
        gDepth.format = desc.format == 19 || desc.format == 20 ? 130 : 129;  // Vulkan's D32_SFLOAT_S8 / D24_UNORM_S8
        gDepth.applied_seq = gStatus.applied_seq;
        gDepth.step_done = gTime.step_done;
        gDepth.views = gStatus.views;
    } else if (desc.width != gDxD.width || desc.height != gDxD.height || desc.format != gDxD.format) {
        return;
    }
    ((DxCopy)dx_context_original(context, CONTEXT_COPY_RESOURCE))(context, gDxD.staging, source);
}

static void vol_depth_copied(void *context, void *source);
static void vol_scene_read(void *context, u32 stage, u32 count, void *const *views);

typedef void(__stdcall *DxSetResources)(void *, u32, u32, void *const *);

static void __stdcall dx_ps_srv_hook(void *context, u32 start, u32 count, void *const *views) {
    vol_scene_read(context, 0, count, views);
    ((DxSetResources)dx_context_original(context, CONTEXT_PS_SET_SHADER_RESOURCES))(context, start, count, views);
}

static void vol_targets(u32 count, void *const *views, void *depth);

static void __stdcall dx_om_targets_hook(void *context, u32 count, void *const *views, void *depth) {
    vol_targets(count, views, depth);
    ((void(__stdcall *)(void *, u32, void *const *, void *))dx_context_original(context, CONTEXT_OM_SET_RENDER_TARGETS))(
        context, count, views, depth);
}

static void __stdcall dx_cs_srv_hook(void *context, u32 start, u32 count, void *const *views) {
    vol_scene_read(context, 1, count, views);
    ((DxSetResources)dx_context_original(context, CONTEXT_CS_SET_SHADER_RESOURCES))(context, start, count, views);
}
static void vol_scene_clear(void *context, void *view);

static void __stdcall dx_copy_region_hook(void *context, void *target, u32 sub, u32 x, u32 y, u32 z, void *source,
                                          u32 source_sub, const struct Box *box) {
    gDxD.hook_calls++;
    ((DxCopyRegion)dx_context_original(context, CONTEXT_COPY_SUBRESOURCE_REGION))(context, target, sub, x, y, z,
                                                                                 source, source_sub, box);
    if (gDepth.state == 1 || gDepth.state == 2)
        dx_depth_copied(context, source);
    vol_depth_copied(context, source);
}

static void __stdcall dx_copy_hook(void *context, void *target, void *source) {
    gDxD.hook_calls++;
    ((DxCopy)dx_context_original(context, CONTEXT_COPY_RESOURCE))(context, target, source);
    if ((gDepth.state == 1 || gDepth.state == 2) && target != gDxD.staging)
        dx_depth_copied(context, source);
    vol_depth_copied(context, source);
}

static void dx_hdr_keep(void *resource);
static void dx_hdr_copy(void);
static void dx_hdr_publish(void);

// Render thread, in the present: arm a requested snapshot, publish a recorded one once its frame has run.
static void dx_depth_present(void) {
    if (gDepth.state == 0 && gDepth.request != gDepth.done) {
        if (!gCap.path_set)
            return depth_fail("no shared file path yet");
        if (!__atomic_load_n(&gDxD.count, __ATOMIC_ACQUIRE))
            return depth_fail("the D3D11 copy hooks are not installed");
        gDxD.armed_at = gCap.presents;
        gDxD.copies = gDxD.depth_copies = 0;
        gHdr.copied = 0;
        dx_hdr_keep(0);
        gDepth.state = 1;
    } else if (gDepth.state == 1 && gCap.presents > gDxD.armed_at + DX_DEPTH_GIVE_UP) {
        u32 expected = 1;
        if (__atomic_compare_exchange_n(&gDepth.state, &expected, 3, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            dx_log_counts("depth: gave up, copies seen ", gDxD.copies, ", from depth-stencil ", gDxD.depth_copies,
                          ", context classes hooked ", gDxD.count);
            dx_log_counts("depth: immediate context reroutes ", gDxD.reroutes, ", ours now ",
                          gDx.context && gDxD.routed && *(void ***)gDx.context == gDxD.routed, ", hook calls ",
                          gDxD.hook_calls);
            depth_fail("the game copied no scene depth");
            dx_hdr_keep(0);
        }
    } else if (gDepth.state == 2 && gHdr.wanted && !gHdr.copied && gCap.presents >= gDepth.recorded_at + 1) {
        dx_hdr_copy();
    } else if (gDepth.state == 2 && gCap.presents >= gDepth.recorded_at + 2) {
        dx_hdr_publish();
        dx_hdr_keep(0);
        struct MappedSubresource mapped;
        if (((HRESULT(__stdcall *)(void *, void *, u32, u32, u32, struct MappedSubresource *))VT(
                gDx.context, CONTEXT_MAP))(gDx.context, gDxD.staging, 0, D3D11_MAP_READ, 0, &mapped) < 0)
            return depth_fail("could not map the D3D11 depth readback texture");
        publish_depth(mapped.data, mapped.row_pitch, gDxD.format == 19 || gDxD.format == 20 ? 8 : 4);
        ((void(__stdcall *)(void *, void *, u32))VT(gDx.context, CONTEXT_UNMAP))(gDx.context, gDxD.staging, 0);
    }
}

// Forced scene clear: the scene pass binds the scene depth and 2+ colour targets, the HDR scene colour
// (R16G16B16A16) first, and clears that once a frame (probe: 5 targets, ClearRenderTargetView right after binding).
// keep: the texture of target gHdr.target, referenced, on a hit.
static int dx_scene_colour(void *context, void *view, void **keep) {
    void *targets[8] = {0}, *depth = 0;
    ((void(__stdcall *)(void *, u32, void **, void **))VT(context, CONTEXT_OM_GET_RENDER_TARGETS))(context, 8, targets,
                                                                                                  &depth);
    u32 count = 0;
    for (int i = 0; i < 8; i++)
        count += targets[i] != 0;
    int hit = depth && count >= 2 && targets[0] == view;
    if (hit) {
        void *resource = 0;
        struct TextureDesc desc;
        ((void(__stdcall *)(void *, void **))VT(view, VIEW_GET_RESOURCE))(view, &resource);
        hit = dx_texture(resource, &desc) && desc.format >= 9 && desc.format <= 14;
        if (resource)
            RELEASE(resource);
        u32 at = gHdr.target;
        if (hit && keep && at < 8 && targets[at])
            ((void(__stdcall *)(void *, void **))VT(targets[at], VIEW_GET_RESOURCE))(targets[at], keep);
    }
    for (int i = 0; i < 8; i++)
        if (targets[i])
            RELEASE(targets[i]);
    if (depth)
        RELEASE(depth);
    return hit;
}

// The HDR scene colour of the armed depth snapshot's frame, kept from its clear until the frame's present copies it.
static struct {
    void *scene;
    volatile u32 lock;
    void *staging;
    u32 width, height, format;
} gDxH;

static void dx_hdr_lock(void) {
    while (__atomic_exchange_n(&gDxH.lock, 1, __ATOMIC_ACQUIRE))
        ;
}

static void dx_hdr_unlock(void) {
    __atomic_store_n(&gDxH.lock, 0, __ATOMIC_RELEASE);
}

// resource 0 drops the kept one. Game threads keep only while the snapshot is armed (the last scene clear before
// the depth copy is the depth's frame's).
static void dx_hdr_keep(void *resource) {
    dx_hdr_lock();
    void *old = gDxH.scene;
    if (resource && gDepth.state != 1) {
        old = resource;
    } else {
        gDxH.scene = resource;
    }
    dx_hdr_unlock();
    if (old)
        RELEASE(old);
}

// Render thread, in a present after the depth's frame (the scene colour isn't redrawn before the next frame's scene
// clear, which comes after this present): the scene colour into the readback texture. gHdr.copied: 1 copied,
// 2 nothing to copy (the add-on finds no -hdr for this present).
static void dx_hdr_copy(void) {
    dx_hdr_lock();
    void *scene = gDxH.scene;
    gDxH.scene = 0;
    dx_hdr_unlock();
    gHdr.copied = 2;
    if (!scene)
        return log_line("hdr: no scene colour seen in the depth's frame");
    struct TextureDesc desc;
    u32 texel = 0;
    // what the add-on decodes: R16G16B16A16 TYPELESS/FLOAT/UNORM, R10G10B10A2, R8G8B8A8, R16G16
    if (dx_texture(scene, &desc)) {
        u32 f = desc.format;
        texel = f >= 9 && f <= 11 ? 8 : f == 23 || f == 24 || (f >= 27 && f <= 29) || (f >= 33 && f <= 35) ? 4 : 0;
    }
    if (!texel || desc.mips != 1 || desc.array != 1 || desc.samples != 1) {
        RELEASE(scene);
        return log_line("hdr: the scene target is not a plain 4 or 8 byte texture");
    }
    if (!gDxH.staging || desc.width != gDxH.width || desc.height != gDxH.height || desc.format != gDxH.format) {
        if (gDxH.staging)
            RELEASE(gDxH.staging);
        gDxH.staging = 0;
        gDxH.width = gDxH.height = gDxH.format = 0;
        struct TextureDesc staging = desc;
        staging.usage = D3D11_USAGE_STAGING;
        staging.bind = staging.misc = 0;
        staging.cpu_access = D3D11_CPU_ACCESS_READ;
        if (((HRESULT(__stdcall *)(void *, const struct TextureDesc *, const void *, void **))VT(
                gDx.device, DEVICE_CREATE_TEXTURE2D))(gDx.device, &staging, 0, &gDxH.staging) < 0) {
            gDxH.staging = 0;
            RELEASE(scene);
            return log_line("hdr: could not create the scene colour readback texture");
        }
        gDxH.width = desc.width;
        gDxH.height = desc.height;
        gDxH.format = desc.format;
    }
    ((DxCopy)dx_context_original(gDx.context, CONTEXT_COPY_RESOURCE))(gDx.context, gDxH.staging, scene);
    RELEASE(scene);
    gHdr.width = desc.width;
    gHdr.height = desc.height;
    gHdr.format = desc.format;  // DXGI's
    gHdr.texel = texel;
    gHdr.copied = 1;
}

static void dx_hdr_publish(void) {
    if (gHdr.copied != 1)
        return;
    struct MappedSubresource mapped;
    if (((HRESULT(__stdcall *)(void *, void *, u32, u32, u32, struct MappedSubresource *))VT(
            gDx.context, CONTEXT_MAP))(gDx.context, gDxH.staging, 0, D3D11_MAP_READ, 0, &mapped) < 0)
        return log_line("hdr: could not map the scene colour readback");
    publish_hdr(mapped.data, mapped.row_pitch);
    ((void(__stdcall *)(void *, void *, u32))VT(gDx.context, CONTEXT_UNMAP))(gDx.context, gDxH.staging, 0);
}

static void __stdcall dx_clear_rtv_hook(void *context, void *view, const float *color) {
    float forced[4];
    int track = gHdr.wanted && gDepth.state == 1;
    void *scene = 0;
    if ((gClear.enabled || track) && view && dx_scene_colour(context, view, track ? &scene : 0)) {
        if (gClear.enabled) {
            for (int i = 0; i < 4; i++)
                forced[i] = gClear.color[i];
            color = forced;
            __atomic_fetch_add(&gClear.forced, 1, __ATOMIC_ACQ_REL);
        }
        if (scene)
            dx_hdr_keep(scene);
    }
    vol_scene_clear(context, view);
    ((DxClearView)dx_context_original(context, CONTEXT_CLEAR_RENDER_TARGET_VIEW))(context, view, color);
}

static void dx_log_counts(const char *a, u32 x, const char *b, u32 y, const char *c, u32 z) {
    char line[160];
    u64 n = 0;
    const char *parts[3] = {a, b, c};
    u32 values[3] = {x, y, z};
    for (int p = 0; p < 3; p++) {
        for (const char *t = parts[p]; *t && n < sizeof(line) - 12; t++)
            line[n++] = *t;
        char digits[11];
        int d = 0;
        do
            digits[d++] = (char)('0' + values[p] % 10);
        while ((values[p] /= 10) && d < 10);
        while (d)
            line[n++] = digits[--d];
    }
    line[n] = 0;
    log_line(line);
}

// 1: hooked now, 0: already hooked or no room, -1: the swap failed.
static int dx_hook_context_class(void **vtable) {
    u32 count = gDxD.count;
    for (u32 i = 0; i < count; i++)
        if (gDxD.classes[i].vtable == vtable)
            return 0;
    if (count >= DX_CONTEXT_CLASSES || vtable[CONTEXT_COPY_SUBRESOURCE_REGION] == (void *)dx_copy_region_hook)
        return 0;
    // Originals are published before the swaps, so a hook running on another thread always finds its class.
    struct DxContextClass *entry = &gDxD.classes[count];
    entry->vtable = vtable;
    entry->copy_region = vtable[CONTEXT_COPY_SUBRESOURCE_REGION];
    entry->copy = vtable[CONTEXT_COPY_RESOURCE];
    entry->clear_rtv = vtable[CONTEXT_CLEAR_RENDER_TARGET_VIEW];
    entry->ps_srv = vtable[CONTEXT_PS_SET_SHADER_RESOURCES];
    entry->cs_srv = vtable[CONTEXT_CS_SET_SHADER_RESOURCES];
    entry->om_targets = vtable[CONTEXT_OM_SET_RENDER_TARGETS];
    __atomic_store_n(&gDxD.count, count + 1, __ATOMIC_RELEASE);
    void *unused;
    int ok = swap_vtable_entry(&vtable[CONTEXT_COPY_SUBRESOURCE_REGION], (void *)dx_copy_region_hook, &unused);
    ok &= swap_vtable_entry(&vtable[CONTEXT_COPY_RESOURCE], (void *)dx_copy_hook, &unused);
    ok &= swap_vtable_entry(&vtable[CONTEXT_CLEAR_RENDER_TARGET_VIEW], (void *)dx_clear_rtv_hook, &unused);
    ok &= swap_vtable_entry(&vtable[CONTEXT_PS_SET_SHADER_RESOURCES], (void *)dx_ps_srv_hook, &unused);
    ok &= swap_vtable_entry(&vtable[CONTEXT_CS_SET_SHADER_RESOURCES], (void *)dx_cs_srv_hook, &unused);
    ok &= swap_vtable_entry(&vtable[CONTEXT_OM_SET_RENDER_TARGETS], (void *)dx_om_targets_hook, &unused);
    return ok ? 1 : -1;
}

#define CONTEXT_METHODS 149  // ID3D11DeviceContext4
#define STUB_BYTES 12

// Points the context at our table (reused if this live table was rerouted before). 1: rerouted, 0: already ours,
// -1: failed.
static int dx_reroute(void *context) {
    void **live = *(void ***)context;
    u32 count = gDxD.count;
    for (u32 i = 0; i < count; i++)
        if (gDxD.classes[i].vtable == live)
            return 0;
    void **table = 0;
    for (u32 i = 0; i < count && !table; i++)
        if (gDxD.classes[i].live == live)
            table = gDxD.classes[i].vtable;
    if (!table) {
        if (count >= DX_CONTEXT_CLASSES || live[CONTEXT_COPY_SUBRESOURCE_REGION] == (void *)dx_copy_region_hook ||
            live[CONTEXT_COPY_RESOURCE] == (void *)dx_copy_hook ||
            live[CONTEXT_CLEAR_RENDER_TARGET_VIEW] == (void *)dx_clear_rtv_hook)
            return -1;
        u64 size = (2 + CONTEXT_METHODS) * 8 + CONTEXT_METHODS * STUB_BYTES;
        u8 *page = VirtualAlloc(0, size, 0x3000, 0x40);  // MEM_COMMIT|MEM_RESERVE, PAGE_EXECUTE_READWRITE
        if (!page)
            return -1;
        table = (void **)page + 2;
        table[-2] = live[-2];  // RTTI words in front of the table (MSVC: [-1], Itanium/mingw: [-2] and [-1])
        table[-1] = live[-1];
        u8 *stubs = page + (2 + CONTEXT_METHODS) * 8;
        for (u32 i = 0; i < CONTEXT_METHODS; i++) {
            u8 *stub = stubs + i * STUB_BYTES;
            u64 entry = (u64)(uptr)&live[i];
            stub[0] = 0x48;  // mov rax, &live[i]; jmp [rax]
            stub[1] = 0xB8;
            memcpy(stub + 2, &entry, 8);
            stub[10] = 0xFF;
            stub[11] = 0x20;
            table[i] = stub;
        }
        table[CONTEXT_COPY_SUBRESOURCE_REGION] = (void *)dx_copy_region_hook;
        table[CONTEXT_COPY_RESOURCE] = (void *)dx_copy_hook;
        table[CONTEXT_CLEAR_RENDER_TARGET_VIEW] = (void *)dx_clear_rtv_hook;
        table[CONTEXT_PS_SET_SHADER_RESOURCES] = (void *)dx_ps_srv_hook;
        table[CONTEXT_CS_SET_SHADER_RESOURCES] = (void *)dx_cs_srv_hook;
        table[CONTEXT_OM_SET_RENDER_TARGETS] = (void *)dx_om_targets_hook;
        FlushInstructionCache(GetCurrentProcess(), page, size);
        struct DxContextClass *entry = &gDxD.classes[count];
        entry->vtable = table;
        entry->live = live;
        __atomic_store_n(&gDxD.count, count + 1, __ATOMIC_RELEASE);
    }
    gDxD.routed = table;
    gDxD.reroutes++;
    __atomic_store_n((void ***)context, table, __ATOMIC_RELEASE);
    return 1;
}

// Render thread, each present: put our table back if the runtime pointed the context elsewhere.
static void dx_keep_routed(void) {
    if (!gDx.context || !gDxD.routed || *(void ***)gDx.context == gDxD.routed)
        return;
    int r = dx_reroute(gDx.context);
    if (gDxD.reroutes <= 3 || r < 0)
        dx_log_counts("capture: the game's immediate context table changed, rerouted ", r > 0, ", reroutes ",
                      gDxD.reroutes, ", classes ", gDxD.count);
}

// probe: the throwaway device at load (its deferred class only); otherwise the game's own, from its first present.
static void dx_hook_scene(void *device, void *immediate, int probe) {
    if (!probe && !gDxD.count)
        return;  // the probe's hooks failed already: no depth or clear on this renderer
    void *deferred = 0;
    ((HRESULT(__stdcall *)(void *, u32, void **))VT(device, DEVICE_CREATE_DEFERRED_CONTEXT))(device, 0, &deferred);
    int b = deferred ? dx_hook_context_class(*(void ***)deferred) : 0;
    if (deferred)
        RELEASE(deferred);
    if (probe) {
        if (b < 0 || !gDxD.count)
            return log_line("capture: D3D11 copy/clear hooks failed");
        gClear.state = 1;
        return log_line("capture: D3D11 depth and clear hooks installed (deferred class)");
    }
    int a = dx_reroute(immediate);
    if (a < 0 || b < 0)
        return log_line("capture: D3D11 copy/clear hooks failed on the game's context");
    dx_log_counts("capture: the game's immediate context rerouted ", (u32)a, ", own deferred class ", (u32)b,
                  ", classes ", gDxD.count);
}

#include "volume.c"
