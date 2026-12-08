// Render size override: the game renders at a size of Blender's choosing, also bigger than the screen lets a
// window be. Nothing touches the window (the window manager clamps it to the screen); the engine is told the client
// area has that size, through tier0 imports swapped in the importing modules' import tables:
// - rendersystemdx11 polls Plat_GetWindowClientSizeOsSpecific for each swapchain's window and makes the swapchain
//   anew when the answer changes, at the mode's size, then ResizeTarget(mode) and ResizeBuffers(0, 0) it (the
//   window's size, which DXGI reads itself with GetClientRect: dxgi.dll's and d3d11.dll's imports of it are swapped
//   for client_rect_hook). Where that can't be swapped resize_buffers_hook passes the size to ResizeBuffers instead,
//   which on Windows sends dxgi back into ResizeBuffers until the game dies (see there). ResizeTarget really resizes the window on Windows (a borderless window isn't held to the screen, Wine's
//   window manager does hold it) and the game then fits it back to the monitor and its buffers with it, so while the
//   size is overridden it does nothing (resize_target_hook);
// - engine2's frame loop sizes the views and their targets from Plat_GetWindowClientBounds, other engine2 and
//   client.dll code reads Plat_GetWindowClientSize.
// D3D11 only (sessions run -dx11). View B's hidden window keeps its real size: twoview.c makes B in the main
// mode, so B follows. Included by bridge.c.

typedef void(__fastcall *ClientSizeOsFn)(HANDLE, i32 *, i32 *);

typedef void(__fastcall *ClientSizeFn)(void *, i32 *, i32 *);
typedef void(__fastcall *ClientBoundsFn)(void *, i32 *, i32 *, i32 *, i32 *);

static ClientSizeOsFn gClientSizeOs;
static ClientSizeFn gClientSize;
static ClientBoundsFn gClientBounds;
static volatile u64 gRenderSize;  // width | height << 32, 0 = the window's own size
static volatile u64 gWindowSize;  // the main window's real client size, last seen
static volatile HANDLE gMainWindow;  // the main swapchain's window
static BOOL(WINAPI *gGetClientRect)(HANDLE, i32 *);
static u32 gClientRectHooks;  // import slots swapped in dxgi.dll and d3d11.dll

static struct {
    char magic[4];  // "DLRR"
    u32 state;      // 0 not installed, 1 installed
    u32 width, height;                // the override (0 = off)
    u32 window_width, window_height;  // the main window's real client size
    u32 frame_width, frame_height;    // the captured frame now
    u32 budget_mb, usage_mb;          // the game's video memory budget and use (DXGI), 0 if unknown
} gResStatus = {{'D', 'L', 'R', 'R'}};

static void __fastcall client_size_os_hook(HANDLE window, i32 *width, i32 *height) {
    gClientSizeOs(window, width, height);
    if (window == gTwo.window)
        return;
    __atomic_store_n(&gWindowSize, (u64)(u32)*width | (u64)(u32)*height << 32, __ATOMIC_RELAXED);
    u64 size = __atomic_load_n(&gRenderSize, __ATOMIC_RELAXED);
    if (size) {
        *width = (i32)(u32)size;
        *height = (i32)(size >> 32);
    }
}

// The engine's own view of the window (engine2 sizes the views and their targets from it, client.dll its
// screen-space maths). Only the game's main window is a PlatWindow here.
static void __fastcall client_size_hook(void *window, i32 *width, i32 *height) {
    gClientSize(window, width, height);
    u64 size = __atomic_load_n(&gRenderSize, __ATOMIC_RELAXED);
    if (size && window) {
        *width = (i32)(u32)size;
        *height = (i32)(size >> 32);
    }
}

// engine2's frame loop: x, y, width, height of the client area; the frame's view size comes from it.
static void __fastcall client_bounds_hook(void *window, i32 *x, i32 *y, i32 *width, i32 *height) {
    gClientBounds(window, x, y, width, height);
    u64 size = __atomic_load_n(&gRenderSize, __ATOMIC_RELAXED);
    if (size && window) {
        *width = (i32)(u32)size;
        *height = (i32)(size >> 32);
    }
}

static int ascii_iequal(const char *a, const char *b) {
    for (; *a && *b; a++, b++) {
        char x = *a >= 'A' && *a <= 'Z' ? *a + 32 : *a, y = *b >= 'A' && *b <= 'Z' ? *b + 32 : *b;
        if (x != y)
            return 0;
    }
    return *a == *b;
}

// Swaps module's import of name (an export of from) for hook. 1 done, 0 not imported, -1 not bound yet (a module
// still loading: the loader would write the slot again).
static int patch_import(uptr module, uptr from, const char *dll, const char *name, void *hook) {
    uptr target = (uptr)GetProcAddress((HANDLE)from, name);
    u32 pe = *(u32 *)(module + 0x3c);
    u32 imports = *(u32 *)(module + pe + 24 + 112 + 8);
    if (!imports || !target)
        return 0;
    for (const u32 *d = (const u32 *)(module + imports); d[3]; d += 5) {
        if (!ascii_iequal((const char *)(module + d[3]), dll))
            continue;
        const u64 *names = (const u64 *)(module + (d[0] ? d[0] : d[4]));
        u64 *slots = (u64 *)(module + d[4]);
        for (u64 i = 0; names[i]; i++) {
            if (names[i] >> 63 || slen((const char *)(module + names[i] + 2)) != slen(name) ||
                !bytes_equal((const u8 *)(module + names[i] + 2), (const u8 *)name, slen(name)))
                continue;
            u64 now = __atomic_load_n(&slots[i], __ATOMIC_ACQUIRE);
            if (now == (u64)hook)
                return 1;
            if (now != target)
                return -1;
            DWORD old;
            if (!VirtualProtect(&slots[i], 8, 0x04, &old))  // PAGE_READWRITE
                return 0;
            __atomic_store_n(&slots[i], (u64)hook, __ATOMIC_RELEASE);
            VirtualProtect(&slots[i], 8, old, &old);
            return 1;
        }
    }
    return 0;
}

// dxgi.dll / d3d11.dll: the window's client size, which ResizeBuffers(0, 0) and DXGI's present scaling read.
static BOOL WINAPI client_rect_hook(HANDLE window, i32 *rect) {
    BOOL ok = gGetClientRect(window, rect);
    u64 size = __atomic_load_n(&gRenderSize, __ATOMIC_RELAXED);
    if (ok && size && window && window == gMainWindow && rect) {
        rect[0] = rect[1] = 0;
        rect[2] = (i32)(u32)size;
        rect[3] = (i32)(size >> 32);
    }
    return ok;
}

// Every slot of module's import tables (plain and delay-loaded, any DLL name: system DLLs import user32 through
// api sets) that imports name; a delay-load slot not bound yet is taken too, our hook never goes through it. Slots
// swapped.
static u32 patch_import_by_name(uptr module, const char *name, void *hook) {
    u32 pe = *(u32 *)(module + 0x3c), swapped = 0;
    for (int kind = 0; kind < 2; kind++) {
        u32 dir = *(u32 *)(module + pe + 24 + 112 + (kind ? 13 : 1) * 8);
        if (!dir)
            continue;
        // plain: 5 dwords (names, time, chain, dll name, slots); delay: 8 dwords (attributes, dll name, handle,
        // slots, names, ...)
        for (const u32 *d = (const u32 *)(module + dir); kind ? d[1] : d[3]; d += kind ? 8 : 5) {
            u32 names_rva = kind ? d[4] : (d[0] ? d[0] : d[4]), slots_rva = kind ? d[3] : d[4];
            if (!names_rva || !slots_rva)
                continue;
            const u64 *names = (const u64 *)(module + names_rva);
            u64 *slots = (u64 *)(module + slots_rva);
            for (u64 i = 0; names[i]; i++) {
                if (names[i] >> 63 || slen((const char *)(module + (u32)names[i] + 2)) != slen(name) ||
                    !bytes_equal((const u8 *)(module + (u32)names[i] + 2), (const u8 *)name, slen(name)))
                    continue;
                DWORD old;
                if (!VirtualProtect(&slots[i], 8, 0x04, &old))
                    continue;
                __atomic_store_n(&slots[i], (u64)hook, __ATOMIC_RELEASE);
                VirtualProtect(&slots[i], 8, old, &old);
                swapped++;
            }
        }
    }
    return swapped;
}

static void install_client_rect(void) {
    HANDLE user32 = GetModuleHandleW(L"user32.dll");
    gGetClientRect = user32 ? (BOOL(WINAPI *)(HANDLE, i32 *))GetProcAddress(user32, "GetClientRect") : 0;
    if (!gGetClientRect)
        return;
    static const WCHAR *const modules[] = {L"dxgi.dll", L"d3d11.dll"};
    for (int i = 0; i < 2; i++) {
        uptr module = (uptr)GetModuleHandleW(modules[i]);
        if (module)
            gClientRectHooks += patch_import_by_name(module, "GetClientRect", (void *)&client_rect_hook);
    }
}

// The renderer makes the swapchain at the mode's size, then resizes its buffers with 0 x 0 (= the window's client
// size, which DXGI reads itself): that one gets the override too.
// Any other size asked for while overridden is the window's (a resize the game saw), so it gets the override as well.
// Windows 2026-12-08: right after the swapchain was remade at the override size, dxgi's ResizeBuffers called back into
// the vtable with the same swapchain and size, and that call again, until the stack ran out (1.4.1: 10000 nested
// calls logged; 1.4.2 handing the nested call to dxgi's own function still looped, no other hook in the slot). Linux
// never nests. A nested call for the same swapchain and size is the one already in progress: it returns S_OK; any
// other nested call goes to dxgi's own function, at most a few deep.
static struct {
    volatile DWORD thread;
    u32 depth, width, height;
    void *swapchain;
} gResizing;

IMPORT u16 WINAPI RtlCaptureStackBackTrace(DWORD, DWORD, void **, DWORD *);
IMPORT void *WINAPI AddVectoredExceptionHandler(u32, long(WINAPI *)(void *));

// "  name.dll+0x1234" for address into line at *n.
static void append_code_address(char *line, u32 *n, u32 room, uptr address) {
    u32 size;
    uptr base = image_of(address, &size);
    WCHAR wide[260];
    DWORD len = base ? GetModuleFileNameW((HANDLE)base, wide, 260) : 0, from = len;
    while (from && wide[from - 1] != '\\' && wide[from - 1] != '/')
        from--;
    if (*n + 2 < room)
        line[(*n)++] = ' ';
    for (DWORD i = from; i < len && *n + 1 < room; i++)
        line[(*n)++] = wide[i] < 128 ? (char)wide[i] : '?';
    uptr value = base ? address - base : address;
    const char *prefix = base ? "+0x" : "0x";
    for (; *prefix && *n + 1 < room; prefix++)
        line[(*n)++] = *prefix;
    int shift = 60;
    while (shift > 0 && !((value >> shift) & 15))
        shift -= 4;
    for (; shift >= 0 && *n + 1 < room; shift -= 4)
        line[(*n)++] = "0123456789abcdef"[(value >> shift) & 15];
    line[*n] = 0;
}

static void log_stack(const char *title, u32 skip) {
    void *frames[14];
    u16 count = RtlCaptureStackBackTrace(skip + 1, 14, frames, 0);
    char line[1024];
    u32 n = 0;
    for (const char *t = title; *t && n + 1 < sizeof(line); t++)
        line[n++] = *t;
    line[n] = 0;
    for (u16 i = 0; i < count; i++)
        append_code_address(line, &n, sizeof(line), (uptr)frames[i]);
    log_line(line);
}

static void resize_log_nested(void *swapchain, u32 width, u32 height, const char *what) {
    static volatile u32 logged;
    u32 seen = __atomic_fetch_add(&logged, 1, __ATOMIC_RELAXED);
    if (seen < 4)
        dx_log_counts("render size: nested ResizeBuffers ", width, " x ", height, what, swapchain == gResizing.swapchain);
    if (seen < 2)
        log_stack("render size: nested ResizeBuffers called from", 1);
}

// While a render size is set (and for a few seconds after): the game's fatal exceptions, with where they happened.
static volatile u32 gCrashLogs;

static long WINAPI crash_logger(void *pointers) {
    const u32 *record = *(const u32 **)pointers;  // EXCEPTION_POINTERS.ExceptionRecord
    u32 code = record[0];
    if (!__atomic_load_n(&gRenderSize, __ATOMIC_RELAXED) ||
        (code != 0xC0000005u && code != 0xC00000FDu && code != 0xC0000409u && code != 0xC000001Du && code != 0xC0000374u) ||
        __atomic_fetch_add(&gCrashLogs, 1, __ATOMIC_RELAXED) >= 3)
        return 0;  // EXCEPTION_CONTINUE_SEARCH
    char line[256];
    u32 n = 0;
    const char *t = "render size: exception ";
    while (*t)
        line[n++] = *t++;
    for (int shift = 28; shift >= 0; shift -= 4)
        line[n++] = "0123456789abcdef"[(code >> shift) & 15];
    for (t = " at"; *t;)
        line[n++] = *t++;
    line[n] = 0;
    append_code_address(line, &n, sizeof(line), *(const uptr *)((const u8 *)record + 16));  // ExceptionAddress
    log_line(line);
    if (code != 0xC00000FDu)  // no stack left to walk one with
        log_stack("render size: exception stack", 0);
    return 0;
}

static HRESULT __stdcall resize_buffers_hook(void *swapchain, u32 count, u32 width, u32 height, u32 format, u32 flags) {
    DWORD me = GetCurrentThreadId();
    u64 size = __atomic_load_n(&gRenderSize, __ATOMIC_RELAXED);
    u32 asked_width = width, asked_height = height;
    if (swapchain != gTwo.dxgi) {
        struct SwapChainDesc desc;
        if (((HRESULT(__stdcall *)(void *, struct SwapChainDesc *))VT(swapchain, SWAPCHAIN_GET_DESC))(swapchain, &desc) >= 0)
            gMainWindow = desc.window;
    }
    if (size && swapchain != gTwo.dxgi && !gClientRectHooks) {
        width = (u32)size;
        height = (u32)(size >> 32);
    }
    if (__atomic_load_n(&gResizing.thread, __ATOMIC_ACQUIRE) == me) {
        if (swapchain == gResizing.swapchain && width == gResizing.width && height == gResizing.height) {
            resize_log_nested(swapchain, asked_width, asked_height, ", the same one: skipped, same swapchain ");
            return 0;
        }
        if (gResizing.depth >= 4) {
            resize_log_nested(swapchain, asked_width, asked_height, ", too deep: skipped, same swapchain ");
            return 0;
        }
        resize_log_nested(swapchain, asked_width, asked_height, ", to dxgi's own, same swapchain ");
        gResizing.depth++;
        HRESULT hr = gResizeBuffersRuntime(swapchain, count, width, height, format, flags);
        gResizing.depth--;
        return hr;
    }
    if (size && swapchain != gTwo.dxgi && (asked_width || asked_height) && (asked_width != width || asked_height != height))
        dx_log_counts("render size: ResizeBuffers asked for ", asked_width, " x ", asked_height, ", overridden, frame ",
                      gCap.width);
    gResizing.swapchain = swapchain;
    gResizing.width = width;
    gResizing.height = height;
    gResizing.depth = 1;
    __atomic_store_n(&gResizing.thread, me, __ATOMIC_RELEASE);
    HRESULT hr = gResizeBuffers(swapchain, count, width, height, format, flags);
    __atomic_store_n(&gResizing.thread, 0, __ATOMIC_RELEASE);
    if (hr < 0)
        dx_log_counts("render size: ResizeBuffers to ", width, " x ", height, " failed, hr ", (u32)hr);
    return hr;
}

static volatile DWORD gTargetThread;

static HRESULT __stdcall resize_target_hook(void *swapchain, const u32 *mode) {
    DWORD me = GetCurrentThreadId();
    if (__atomic_load_n(&gTargetThread, __ATOMIC_ACQUIRE) == me)
        return gResizeTargetRuntime(swapchain, mode);
    if (__atomic_load_n(&gRenderSize, __ATOMIC_RELAXED) && swapchain != gTwo.dxgi)
        return 0;
    __atomic_store_n(&gTargetThread, me, __ATOMIC_RELEASE);
    HRESULT hr = gResizeTarget(swapchain, mode);
    __atomic_store_n(&gTargetThread, 0, __ATOMIC_RELEASE);
    return hr;
}

static volatile u32 gMemoryRequest, gMemoryDone;

static const GUID kIID_IDXGIDevice = {0x54ec77fa, 0x1377, 0x44e6, {0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c}};
static const GUID kIID_IDXGIAdapter3 = {0x645967a4, 0x1392, 0x4310, {0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd}};
#define DXGI_DEVICE_GET_ADAPTER 7
#define ADAPTER3_QUERY_VIDEO_MEMORY_INFO 14

// Render thread, in the main view's present: the adapter's local memory budget and use, when asked (status packets
// ask; the answer is in the next one).
static void res_present(void *swapchain) {
    u32 request = __atomic_load_n(&gMemoryRequest, __ATOMIC_ACQUIRE);
    if (request == gMemoryDone)
        return;
    gMemoryDone = request;
    void *device = 0, *adapter = 0, *adapter3 = 0;
    typedef HRESULT(__stdcall * QueryFn)(void *, const GUID *, void **);
    if (((QueryFn)VT(swapchain, SWAPCHAIN_GET_DEVICE))(swapchain, &kIID_IDXGIDevice, &device) < 0 || !device)
        return;
    if (((HRESULT(__stdcall *)(void *, void **))VT(device, DXGI_DEVICE_GET_ADAPTER))(device, &adapter) >= 0 && adapter &&
        ((QueryFn)VT(adapter, 0))(adapter, &kIID_IDXGIAdapter3, &adapter3) >= 0 && adapter3) {
        u64 info[4] = {0};  // budget, current usage, available for reservation, current reservation
        if (((HRESULT(__stdcall *)(void *, u32, u32, u64 *))VT(adapter3, ADAPTER3_QUERY_VIDEO_MEMORY_INFO))(
                adapter3, 0, 0, info) >= 0) {
            gResStatus.budget_mb = (u32)(info[0] >> 20);
            gResStatus.usage_mb = (u32)(info[1] >> 20);
        }
        RELEASE(adapter3);
    }
    if (adapter)
        RELEASE(adapter);
    RELEASE(device);
}

static const struct {
    const WCHAR *module;
    const char *name;
    void *hook;
} kSizeImports[] = {
    {L"rendersystemdx11.dll", "Plat_GetWindowClientSizeOsSpecific", (void *)&client_size_os_hook},
    {L"engine2.dll", "Plat_GetWindowClientSize", (void *)&client_size_hook},
    {L"client.dll", "Plat_GetWindowClientSize", (void *)&client_size_hook},
    {L"engine2.dll", "Plat_GetWindowClientBounds", (void *)&client_bounds_hook},
};

// Worker thread, once client.dll is in. A module whose imports aren't bound yet is tried again for a while.
static void install_resolution(void) {
    uptr tier0 = (uptr)GetModuleHandleW(L"tier0.dll");
    gClientSizeOs = tier0 ? (ClientSizeOsFn)GetProcAddress((HANDLE)tier0, "Plat_GetWindowClientSizeOsSpecific") : 0;
    gClientSize = tier0 ? (ClientSizeFn)GetProcAddress((HANDLE)tier0, "Plat_GetWindowClientSize") : 0;
    gClientBounds = tier0 ? (ClientBoundsFn)GetProcAddress((HANDLE)tier0, "Plat_GetWindowClientBounds") : 0;
    if (!gClientSizeOs || !gClientSize || !gClientBounds)
        return log_line("render size: tier0 window functions not found");
    u32 n = sizeof(kSizeImports) / sizeof(*kSizeImports), done = 0;
    int state[sizeof(kSizeImports) / sizeof(*kSizeImports)] = {0};
    for (int tries = 0; tries < 300 && done < n; tries++) {
        if (tries)
            Sleep(100);
        done = 0;
        for (u32 i = 0; i < n; i++) {
            uptr module = (uptr)GetModuleHandleW(kSizeImports[i].module);
            if (state[i] != -1 && tries)
                done++;
            else if (!module)
                done++, state[i] = 0;
            else if ((state[i] = patch_import(module, tier0, "tier0.dll", kSizeImports[i].name, kSizeImports[i].hook)) != -1)
                done++;
        }
    }
    gResStatus.state = state[0] == 1 && state[1] == 1 && state[3] == 1 && gResizeBuffers;
    install_client_rect();
    AddVectoredExceptionHandler(1, crash_logger);
    if (gResStatus.state)
        dx_log_counts("render size hooks installed, GetClientRect slots in dxgi/d3d11 ", gClientRectHooks,
                      ", ResizeBuffers gets the size itself ", !gClientRectHooks, ", tier0 imports ", n);
    else
        log_line("render size: imports not found, no render size override");
}

// [width u32, height u32 (0, 0: the window's size)] -> gResStatus; without a size only the status
static void resolution_request(const u8 *packet, int set) {
    if (set && gResStatus.state) {
        u32 width = *(const u32 *)(packet + 4), height = *(const u32 *)(packet + 8);
        if (width > 16384 || height > 16384 || !width || !height)  // 16384: D3D11's texture limit
            width = height = 0;
        u64 old = __atomic_exchange_n(&gRenderSize, (u64)width | (u64)height << 32, __ATOMIC_RELAXED);
        if (old != ((u64)width | (u64)height << 32))
            dx_log_counts("render size: ", width, " x ", height, " (0: the window's), frame now ", gCap.width);
    }
    u64 size = __atomic_load_n(&gRenderSize, __ATOMIC_RELAXED), window = __atomic_load_n(&gWindowSize, __ATOMIC_RELAXED);
    gResStatus.width = (u32)size;
    gResStatus.height = (u32)(size >> 32);
    gResStatus.window_width = (u32)window;
    gResStatus.window_height = (u32)(window >> 32);
    gResStatus.frame_width = gCap.width;
    gResStatus.frame_height = gCap.height;
    __atomic_fetch_add(&gMemoryRequest, 1, __ATOMIC_RELEASE);
}
