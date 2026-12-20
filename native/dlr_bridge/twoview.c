// Second live view (D3D11 only): view B, a second camera drawn in the same frames as the main view (A), into a
// swapchain of its own on a hidden window; capture_dx11.c reads it into <frame file>-b. Included by bridge.c.
//
// CLoopModeGame::AddViewsToSceneSystem hands the CViewRender's view to the engine once per frame. The hook runs it a
// second time with CViewRender::OnRenderStart redone for camera B (setup_hook sees gPass) and a copy of the engine
// loop state whose swapchain handle is B's: the engine's per-player view takes its output_color_back_buffer from it.
// The engine's rendersystem device then presents B's swapchain.
//
// Everything the pipeline keeps per player is computed once a frame for A. Post processing (exposure) is shared on
// purpose: B with its own state never gets its exposure updated. The volumetric fog is per view (its froxel volume
// follows the camera), so B has its own CVolumetricFog swapped into the session's per-player array while B draws;
// the game only feeds A's, so its parameter and fog volume calls are mirrored into B's.

#define VIEW_RENDER_START_SLOT 4  // CViewRender::OnRenderStart: calls SetUpView
#define LOOP_ADD_VIEWS_SLOT 6
#define LOOP_SESSION 0x60          // CLoopModeGame's CRenderingWorldSession
#define LOOP_STATE_SWAPCHAIN 0x8   // EngineLoopState: the window's swapchain handle
#define LOOP_STATE_SIZE 0x200      // copied whole; the engine reads less
#define SCENE_UTILS_CREATE_FOG 20  // CSceneUtils (scenesystem "SceneUtils_001") vtable slots
#define SCENE_UTILS_DESTROY_FOG 21
#define FOG_SET_PARAMS_SLOT 1  // CVolumetricFog vtable slots: per-frame parameters, fog volume set / remove
#define FOG_SET_VOLUME_SLOT 5
#define FOG_REMOVE_VOLUME_SLOT 6
#define FOG_VOLUMES 0x8  // count, then the array of 0xa0-byte entries: params, id at +0x8c, owner at +0x98
#define FOG_VOLUME_SIZE 0xa0
#define FOG_VOLUME_ID 0x8c
#define FOG_VOLUME_OWNER 0x98
#define DEVICE_CREATE_SWAPCHAIN_SLOT 1  // CRenderDeviceDx11 (rendersystemdx11) vtable slots
#define DEVICE_DESTROY_SWAPCHAIN_SLOT 2
#define DEVICE_GET_MODE_SLOT 4
#define DEVICE_PRESENT_SLOT 16
#define SWAPCHAIN_MODE_SIZE 0x28  // width at +8, height at +12, flags byte at +0x26 (0x20: the main window)
#define SWAPCHAIN_MODE_MAIN 0x20
static const u8 kAddViewsPrologue[] = {0x48, 0x89, 0x5c, 0x24, 0x20, 0x4c, 0x89, 0x44, 0x24, 0x18, 0x55};

struct SecondView {
    char magic[4];  // "DLR2"
    u32 seq;
    u32 flags;  // bit 0: draw view B
    float origin[3];
    float angles[3];
    float fov;     // 0 = the main view's
    float aspect;  // 0 = the window's
};
#define SECOND_ON 1u

struct SecondStatus {
    char magic[4];  // "DLR2"
    u32 state;      // 0 off, 1 drawing, 2 unavailable (see message)
    u32 applied_seq;  // the last view B drawn
    i32 width, height;
    u32 pad;
    u64 published;  // frames written to <frame file>-b
    char message[64];
};

#define PASS_MAIN 0
#define PASS_SECOND 1
#define PASS_RESTORE 2
static volatile u32 gSecondLock;
static struct SecondView gSecond;
static struct SecondStatus gSecondStatus = {{'D', 'L', 'R', '2'}};
typedef void *(__fastcall *AddViewsFn)(void *, void *, void *, double, double, void *, void *);
typedef void(__fastcall *FogParamsFn)(uptr, const void *);
typedef void(__fastcall *FogVolumeFn)(uptr, void *, void *, void *, u64);

static struct {
    volatile u32 pass;
    void *view_render;  // the CViewRender SetUpView last ran for
    AddViewsFn add_views;
    int found, failed;
    uptr fog_vtable, scene_utils, device;
    u64 session_fog;  // offset of the session's per-player CVolumetricFog array, 0 until found
    i64 fog_searched;  // when it was last looked for
    int fog_logged;
    uptr fog_a, fog_b;  // A's (the session's player 0) and B's
    FogParamsFn fog_params;
    FogVolumeFn fog_volume[2];  // set, remove
    u64 handle;  // B's swapchain
    HANDLE window;
    void *dxgi;  // its IDXGISwapChain (capture_dx11.c)
    u8 mode[SWAPCHAIN_MODE_SIZE];
    u8 state[LOOP_STATE_SIZE] __attribute__((aligned(16)));
    struct SecondView drawing;  // the view the running pass B draws
} gTwo;

static struct SecondView second_view(void) {
    struct SecondView v;
    u32 before, after;
    do {
        before = gSecondLock;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        v = gSecond;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        after = gSecondLock;
    } while (before != after || (before & 1));
    return v;
}

static void second_fail(const char *text) {
    gTwo.failed = 1;
    gSecondStatus.state = 2;
    u64 i = 0;
    for (; text[i] && i < sizeof(gSecondStatus.message) - 1; i++)
        gSecondStatus.message[i] = text[i];
    gSecondStatus.message[i] = 0;
    log_line(text);
}

static int dx_is_swapchain(void *object);

static uptr vtable_of(uptr object) {
    uptr vtable = 0;
    return object && safe_read(object, &vtable, 8) ? vtable : 0;
}

static void __fastcall fog_params_hook(uptr fog, const void *params) {
    gTwo.fog_params(fog, params);
    if (fog == gTwo.fog_a && gTwo.fog_b)
        gTwo.fog_params(gTwo.fog_b, params);
}

static void __fastcall fog_set_volume_hook(uptr fog, void *a, void *b, void *c, u64 d) {
    gTwo.fog_volume[0](fog, a, b, c, d);
    if (fog == gTwo.fog_a && gTwo.fog_b)
        gTwo.fog_volume[0](gTwo.fog_b, a, b, c, d);
}

static void __fastcall fog_remove_volume_hook(uptr fog, void *a, void *b, void *c, u64 d) {
    gTwo.fog_volume[1](fog, a, b, c, d);
    if (fog == gTwo.fog_a && gTwo.fog_b)
        gTwo.fog_volume[1](gTwo.fog_b, a, b, c, d);
}

static int swap_vtable_slot(uptr *slot, void *hook, void **original) {
    DWORD old;
    if (!VirtualProtect(slot, 8, 0x04, &old))  // PAGE_READWRITE
        return 0;
    *original = (void *)*slot;
    __atomic_store_n(slot, (uptr)hook, __ATOMIC_SEQ_CST);
    VirtualProtect(slot, 8, old, &old);
    return 1;
}

// The objects pass B needs, found by class (main thread, first frame with view B on).
static int second_find(void) {
    if (gTwo.found || gTwo.failed)
        return gTwo.found && !gTwo.failed;
    uptr scene = (uptr)GetModuleHandleW(L"scenesystem.dll"), rs = (uptr)GetModuleHandleW(L"rendersystemdx11.dll");
    if (GetModuleHandleW(L"rendersystemvulkan.dll") || !rs)
        return second_fail("two views need the D3D11 renderer"), 0;
    Factory scene_factory = scene ? (Factory)GetProcAddress((HANDLE)scene, "CreateInterface") : 0;
    gTwo.scene_utils = scene_factory ? (uptr)scene_factory("SceneUtils_001", 0) : 0;
    gTwo.fog_vtable = scene ? rtti_vtable(scene, ".?AVCVolumetricFog@@") : 0;
    if (!gTwo.scene_utils || vtable_of(gTwo.scene_utils) != rtti_vtable(scene, ".?AVCSceneUtils@@") ||
        !gTwo.fog_vtable)
        return second_fail("view B: scenesystem classes not found (game update?)"), 0;
    uptr device_vtable = rtti_vtable(rs, ".?AVCRenderDeviceDx11@@"), data;
    u64 size;
    if (device_vtable && section_range(rs, ".data", &data, &size))
        for (u64 at = 0; at + 8 <= size && !gTwo.device; at += 8)
            if (*(uptr *)(data + at) == device_vtable)
                gTwo.device = data + at;
    if (!gTwo.device)
        return second_fail("view B: the render device not found (game update?)"), 0;
    uptr *fog_slots = (uptr *)gTwo.fog_vtable;
    if (!swap_vtable_slot(fog_slots + FOG_SET_PARAMS_SLOT, (void *)&fog_params_hook, (void **)&gTwo.fog_params) ||
        !swap_vtable_slot(fog_slots + FOG_SET_VOLUME_SLOT, (void *)&fog_set_volume_hook, (void **)&gTwo.fog_volume[0]) ||
        !swap_vtable_slot(fog_slots + FOG_REMOVE_VOLUME_SLOT, (void *)&fog_remove_volume_hook,
                          (void **)&gTwo.fog_volume[1]))
        return second_fail("view B: could not hook the fog"), 0;
    gTwo.found = 1;
    return 1;
}

// The session's fog array, looked for again every second until found. A Windows user (2026-12-17, game revision
// 11337474) had none when B first turned on, which used to turn B off for good; B draws with A's fog meanwhile.
static int second_fog_find(uptr session) {
    if (gTwo.session_fog)
        return 1;
    i64 now;
    QueryPerformanceCounter(&now);
    if (gTwo.fog_searched && now - gTwo.fog_searched < gFrequency)
        return 0;
    gTwo.fog_searched = now;
    for (u64 at = 8; at < 0x8000 && !gTwo.session_fog; at += 8) {
        uptr array = 0, fog = 0;
        if (safe_read(session + at, &array, 8) && array && safe_read(array, &fog, 8) &&
            vtable_of(fog) == gTwo.fog_vtable)
            gTwo.session_fog = at;
    }
    if (!gTwo.session_fog && !gTwo.fog_logged) {
        gTwo.fog_logged = 1;
        log_line("view B: the session's fog not found yet: B draws with the main view's fog until it is");
    } else if (gTwo.session_fog && gTwo.fog_logged) {
        log_line("view B: the session's fog found");
    }
    return gTwo.session_fog != 0;
}

// B's fog follows the session's: made again (with A's fog volumes) when the session's changes, as on a map load.
// Also while B is off: the mirrored volumes point at their map's objects.
static void second_fog(uptr session) {
    if (!second_fog_find(session))
        return;
    uptr *array = *(uptr **)(session + gTwo.session_fog);
    uptr fog_a = array ? array[0] : 0;
    if (fog_a == gTwo.fog_a)
        return;
    uptr *utils = *(uptr **)gTwo.scene_utils;
    gTwo.fog_a = 0;
    if (gTwo.fog_b)
        ((void(__fastcall *)(uptr, uptr))utils[SCENE_UTILS_DESTROY_FOG])(gTwo.scene_utils, gTwo.fog_b);
    gTwo.fog_b = 0;
    if (vtable_of(fog_a) != gTwo.fog_vtable)
        return;
    uptr fog_b = ((uptr(__fastcall *)(uptr))utils[SCENE_UTILS_CREATE_FOG])(gTwo.scene_utils);
    if (!fog_b)
        return;
    i32 count = *(i32 *)(fog_a + FOG_VOLUMES);
    u8 *volumes = *(u8 **)(fog_a + FOG_VOLUMES + 8);
    for (i32 i = 0; i < count; i++) {
        u8 *v = volumes + FOG_VOLUME_SIZE * i;
        gTwo.fog_volume[0](fog_b, *(void **)(v + FOG_VOLUME_OWNER), (void *)(uptr) * (u32 *)(v + FOG_VOLUME_ID), v, 0);
    }
    gTwo.fog_b = fog_b;
    gTwo.fog_a = fog_a;
}

static uptr device_fn(u32 slot) {
    return (*(uptr **)gTwo.device)[slot];
}

// B's swapchain on a hidden window, in the main window's mode (the pipeline's targets follow the main window: B at
// another size draws garbage). A new mode makes a new one: the device's mode change (a resize) hangs the game for a
// window that never gets resized.
static void second_drop_swapchain(void) {
    if (gTwo.handle)
        ((void(__fastcall *)(uptr, u64))device_fn(DEVICE_DESTROY_SWAPCHAIN_SLOT))(gTwo.device, gTwo.handle);
    HANDLE user32 = GetModuleHandleW(L"user32.dll");
    if (gTwo.window && user32)
        ((BOOL(WINAPI *)(HANDLE))GetProcAddress(user32, "DestroyWindow"))(gTwo.window);
    gTwo.handle = 0;
    gTwo.window = 0;
    gTwo.dxgi = 0;
}

static int second_swapchain(u64 main_handle) {
    const u8 *main_mode = ((const u8 *(__fastcall *)(uptr, u64))device_fn(DEVICE_GET_MODE_SLOT))(gTwo.device,
                                                                                                    main_handle);
    u8 mode[SWAPCHAIN_MODE_SIZE];
    if (!main_mode || !safe_read((uptr)main_mode, mode, sizeof(mode)))
        return 0;
    mode[0x26] &= ~SWAPCHAIN_MODE_MAIN;
    if (gTwo.handle) {
        if (bytes_equal(mode, gTwo.mode, sizeof(mode)))
            return 1;
        second_drop_swapchain();
    }
    HANDLE user32 = LoadLibraryExW(L"user32.dll", 0, 0);
    typedef HANDLE(WINAPI * CreateWindowFn)(DWORD, const WCHAR *, const WCHAR *, DWORD, int, int, int, int, HANDLE,
                                            HANDLE, HANDLE, void *);
    CreateWindowFn create_window = user32 ? (CreateWindowFn)GetProcAddress(user32, "CreateWindowExW") : 0;
    HANDLE window = gTwo.window = create_window ? create_window(0, L"STATIC", L"dlr view B", 0x80000000u, 0, 0, *(i32 *)(mode + 8),
                                                  *(i32 *)(mode + 12), 0, 0, 0, 0)  // WS_POPUP, never shown
                                  : 0;
    if (!window)
        return second_fail("view B: could not make its window"), 0;
    typedef u64(__fastcall * CreateFn)(uptr, void *, HANDLE, const void *, const char *);
    gTwo.handle = ((CreateFn)device_fn(DEVICE_CREATE_SWAPCHAIN_SLOT))(gTwo.device, 0, window, mode, "dlr view B");
    if (!gTwo.handle) {
        second_drop_swapchain();
        return second_fail("view B: could not make its swapchain"), 0;
    }
    memcpy(gTwo.mode, mode, sizeof(mode));
    // Its IDXGISwapChain, a field of the CSwapChainDx11 after the mode (the mode getter points into the object).
    uptr b_mode = (uptr)((const u8 *(__fastcall *)(uptr, u64))device_fn(DEVICE_GET_MODE_SLOT))(gTwo.device,
                                                                                               gTwo.handle);
    for (u64 at = SWAPCHAIN_MODE_SIZE; at < 0x400 && !gTwo.dxgi; at += 8) {
        uptr object = 0;
        if (safe_read(b_mode + at, &object, 8) && vtable_of(object) && dx_is_swapchain((void *)object))
            gTwo.dxgi = (void *)object;
    }
    if (!gTwo.dxgi) {
        second_drop_swapchain();
        return second_fail("view B: its DXGI swapchain not found"), 0;
    }
    return 1;
}

static void *__fastcall add_views_hook(void *self, void *out, void *state, double render_time, double real_time,
                                       void *viewport, void *back) {
    i64 now;
    QueryPerformanceCounter(&now);
    struct SecondView v = second_view();
    uptr session = *(uptr *)((uptr)self + LOOP_SESSION);
    if (gTwo.found && !gTwo.failed && session)
        second_fog(session);
    if (!(v.flags & SECOND_ON) || now - gLastPacket > RELEASE_AFTER * gFrequency || !gTwo.view_render || !session) {
        if (!gTwo.failed)
            gSecondStatus.state = 0;
        return gTwo.add_views(self, out, state, render_time, real_time, viewport, back);
    }
    if (!second_find())
        return gTwo.add_views(self, out, state, render_time, real_time, viewport, back);
    second_fog(session);
    // The engine reads the loop state through the pointer; its size isn't known, the copy only has to cover it.
    if (!second_swapchain(*(u64 *)((uptr)state + LOOP_STATE_SWAPCHAIN)) ||
        !safe_read((uptr)state, gTwo.state, sizeof(gTwo.state)))
        return gTwo.add_views(self, out, state, render_time, real_time, viewport, back);
    void *result = gTwo.add_views(self, out, state, render_time, real_time, viewport, back);
    u8 kept[16];
    memcpy(kept, out, sizeof(kept));
    *(u64 *)(gTwo.state + LOOP_STATE_SWAPCHAIN) = gTwo.handle;
    typedef void(__fastcall * RenderStartFn)(void *);
    RenderStartFn render_start = (RenderStartFn)(*(uptr **)gTwo.view_render)[VIEW_RENDER_START_SLOT];
    uptr *fogs = gTwo.session_fog ? *(uptr **)(session + gTwo.session_fog) : 0;
    int swap_fog = gTwo.fog_b && fogs && fogs[0] == gTwo.fog_a;
    if (swap_fog)
        fogs[0] = gTwo.fog_b;
    gTwo.drawing = v;
    gTwo.pass = PASS_SECOND;
    render_start(gTwo.view_render);
    gTwo.add_views(self, out, gTwo.state, render_time, real_time, viewport, back);
    if (swap_fog)
        fogs[0] = gTwo.fog_a;
    ((void(__fastcall *)(uptr, u64, u64))device_fn(DEVICE_PRESENT_SLOT))(gTwo.device, gTwo.handle, 0);
    gTwo.pass = PASS_RESTORE;
    render_start(gTwo.view_render);
    gTwo.pass = PASS_MAIN;
    memcpy(out, kept, sizeof(kept));
    gSecondStatus.state = 1;
    gSecondStatus.applied_seq = v.seq;
    gSecondStatus.width = *(i32 *)(gTwo.mode + 8);
    gSecondStatus.height = *(i32 *)(gTwo.mode + 12);
    return result;
}

// setup_hook's work in the passes the add-views hook adds: B's camera, then A's again for the rest of the frame.
static void second_setup(uptr view) {
    if (gTwo.pass == PASS_SECOND) {
        const struct SecondView *v = &gTwo.drawing;
        apply(view, v->origin, v->angles);
        if (v->fov > 1.0f && v->fov < 179.0f)
            *(float *)(view + VIEW_FOV) = v->fov;
        if (v->aspect > 0.01f)
            *(float *)(view + VIEW_ASPECT) = v->aspect;
        return;
    }
    struct Command c = main_command();
    if (!(c.flags & FLAG_OVERRIDE))
        return;
    apply(view, c.origin, c.angles);
    if (c.fov > 1.0f && c.fov < 179.0f)
        *(float *)(view + VIEW_FOV) = c.fov;
    if (c.aspect > 0.01f)
        *(float *)(view + VIEW_ASPECT) = c.aspect;
}

static int install_add_views_hook(void) {
    uptr vtable = rtti_vtable(gClient, ".?AVCLoopModeGame@@");
    if (!vtable)
        return 0;
    uptr *slot = (uptr *)vtable + LOOP_ADD_VIEWS_SLOT;
    if (!bytes_equal((const u8 *)*slot, kAddViewsPrologue, sizeof(kAddViewsPrologue)))
        return 0;
    return swap_vtable_slot(slot, (void *)&add_views_hook, (void **)&gTwo.add_views);
}
