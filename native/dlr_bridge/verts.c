// Vertex buffers of loaded models, rewritten from Blender (faces). Included by capture.c. The D3D11 renderer's
// side (CreateBuffer/Release hooks, UpdateSubresource in the present) is in capture_dx11.c and shares gVerts.
//
// The game skins on the GPU: a compute pass reads each skinned model's own vertex buffer (the one made when the
// model loaded) every frame and writes the posed vertices into a shared pool, so new rest-space vertices copied
// into that buffer show in the next frame. The bridge swaps the renderer's vkCreateBuffer/vkDestroyBuffer slots to
// know every live buffer and its size (an add-on model's vertex buffer is found by its exact byte size, then
// checked by reading it back), and records the copies on the present queue, fenced by barriers on both sides.

IMPORT u64 WINAPI VirtualQuery(const void *, void *, u64);

typedef i32 (*VkBindBuffers2)(void *, u32, const void *);
typedef void (*VkCmdCopyBuffer)(void *, u64, u64, u32, const u64 *);  // regions: src offset, dst offset, size

#define VK_USAGE_TRANSFER_DST 2u
#define VK_USAGE_VERTEX 0x80u
#define VK_STAGE_ALL 0x10000u
#define VK_ACCESS_MEMORY_READ 0x8000u
#define VK_ACCESS_MEMORY_WRITE 0x10000u
#define VERT_BUFFERS 16384
#define VERT_STAGING (16u << 20)
#define VERT_COPIES 64

static struct {
    VkCreate create_buffer;
    VkDestroy destroy_buffer;
    VkBindBufferMemory bind;
    VkBindBuffers2 bind2;
    VkCmdCopyBuffer copy_buffer;
    volatile u32 lock;
    u32 count;
    struct {
        u64 handle, size;
        u32 usage, bound;  // only bound buffers are ever copied: a copy touching one without memory faults the GPU
    } live[VERT_BUFFERS];
    u32 overflow, vma_slots;
    uptr create_value, destroy_value, bind_value, bind2_value;
    int ready;  // -1 failed
    void *commands;
    u64 fence, buffer, memory;
    u8 *mapped;
    volatile u32 busy;  // a copy is on the GPU (fence not seen yet)
    // one request at a time, from the net thread: op 0 set up only, 1 write (staging -> buffers), 2 read
    volatile u32 pending;
    u32 op, copy_count;
    struct {
        u64 target, staging;
        u32 offset, length;
    } copies[VERT_COPIES];
    volatile u32 done;  // pending value the GPU finished
    u32 skipped;        // copies of the last write whose buffer was gone
    char message[64];
    // the add-on's vertex file (shared memory, like the frame file)
    HANDLE file, mapping;
    u8 *view;
    u64 view_size;
} gVerts;

static void verts_lock(void) {
    while (__atomic_exchange_n(&gVerts.lock, 1, __ATOMIC_ACQUIRE))
        ;
}

static void verts_unlock(void) {
    __atomic_store_n(&gVerts.lock, 0, __ATOMIC_RELEASE);
}

static i32 create_buffer_hook(void *device, const void *info, const void *alloc, u64 *out) {
    const u8 *b = info;
    u32 usage = *(const u32 *)(b + 32);
    u8 copy[64];
    if (usage & VK_USAGE_VERTEX) {
        memcpy(copy, b, 56);
        *(u32 *)(copy + 32) = usage | VK_USAGE_TRANSFER_DST | VK_USAGE_TRANSFER_SRC;
        info = copy;
    }
    i32 result = gVerts.create_buffer(device, info, alloc, out);
    if (result && info == copy)
        result = gVerts.create_buffer(device, b, alloc, out);
    if (!result) {
        verts_lock();
        if (gVerts.count < VERT_BUFFERS) {
            gVerts.live[gVerts.count].handle = *out;
            gVerts.live[gVerts.count].size = *(const u64 *)(b + 24);
            gVerts.live[gVerts.count].usage = usage;
            gVerts.live[gVerts.count].bound = 0;
            gVerts.count++;
        } else {
            gVerts.overflow++;
        }
        verts_unlock();
    }
    return result;
}

static void verts_bound(u64 buffer) {
    verts_lock();
    for (u32 i = 0; i < gVerts.count; i++)
        if (gVerts.live[i].handle == buffer) {
            gVerts.live[i].bound = 1;
            break;
        }
    verts_unlock();
}

static i32 bind_hook(void *device, u64 buffer, u64 memory, u64 offset) {
    i32 result = gVerts.bind(device, buffer, memory, offset);
    if (!result)
        verts_bound(buffer);
    return result;
}

static i32 bind2_hook(void *device, u32 count, const void *infos) {
    i32 result = gVerts.bind2(device, count, infos);
    if (!result)
        for (u32 i = 0; i < count; i++)
            verts_bound(*(const u64 *)((const u8 *)infos + 40 * i + 16));  // VkBindBufferMemoryInfo.buffer
    return result;
}

static void destroy_buffer_hook(void *device, u64 buffer, const void *alloc) {
    verts_lock();
    for (u32 i = 0; i < gVerts.count; i++)
        if (gVerts.live[i].handle == buffer) {
            gVerts.live[i] = gVerts.live[--gVerts.count];
            break;
        }
    verts_unlock();
    gVerts.destroy_buffer(device, buffer, alloc);
}

static int verts_alive(u64 handle, u64 end) {
    int ok = 0;
    verts_lock();
    for (u32 i = 0; i < gVerts.count; i++)
        if (gVerts.live[i].handle == handle) {
            ok = gVerts.live[i].bound && end <= gVerts.live[i].size;
            break;
        }
    verts_unlock();
    return ok;
}

static void verts_fail(const char *text) {
    u64 i = 0;
    for (; text[i] && i < sizeof(gVerts.message) - 1; i++)
        gVerts.message[i] = text[i];
    gVerts.message[i] = 0;
}

static int verts_prepare(void) {
    void *device = gCap.device;
    gVerts.copy_buffer = (VkCmdCopyBuffer)vk.get_device_proc(device, "vkCmdCopyBuffer");
    if (!gVerts.copy_buffer)
        return verts_fail("no vkCmdCopyBuffer"), 0;
    struct {
        u32 type;
        const void *next;
        u64 pool;
        u32 level, count;
    } alloc = {40, 0, gCap.pool, 0, 1};
    struct {
        u32 type;
        const void *next;
        u32 flags;
    } fence_info = {8, 0, 0};
    if (vk.allocate_commands(device, &alloc, &gVerts.commands) || vk.create_fence(device, &fence_info, 0, &gVerts.fence))
        return verts_fail("could not create the upload commands"), 0;
    struct {
        u32 type;
        const void *next;
        u32 flags;
        u64 size;
        u32 usage, sharing, family_count;
        const u32 *families;
    } buffer_info = {12, 0, 0, VERT_STAGING, VK_USAGE_TRANSFER_SRC | VK_USAGE_TRANSFER_DST, 0, 0, 0};
    u64 requirements[3];
    if (gVerts.create_buffer(device, &buffer_info, 0, &gVerts.buffer))
        return verts_fail("could not create the staging buffer"), 0;
    vk.buffer_requirements(device, gVerts.buffer, requirements);
    int type = pick_memory_type((u32)requirements[2]);
    struct {
        u32 type;
        const void *next;
        u64 size;
        u32 memory_type;
    } memory_info = {5, 0, requirements[0], (u32)type};
    if (type < 0 || vk.allocate_memory(device, &memory_info, 0, &gVerts.memory) ||
        vk.bind_buffer(device, gVerts.buffer, gVerts.memory, 0) ||
        vk.map_memory(device, gVerts.memory, 0, ~0ull, 0, (void **)&gVerts.mapped))
        return verts_fail("could not map the staging buffer"), 0;
    return 1;
}

// Render thread, before the present: the copy runs after everything the game submitted so far and before any of
// the next frame's work on this queue.
static void verts_present(void *queue) {
    if (gVerts.busy) {
        if (vk.wait_fences(gCap.device, 1, &gVerts.fence, 1, 0))
            return;
        vk.reset_fences(gCap.device, 1, &gVerts.fence);
        __atomic_store_n(&gVerts.done, gVerts.busy, __ATOMIC_RELEASE);
        gVerts.busy = 0;
    }
    u32 pending = __atomic_load_n(&gVerts.pending, __ATOMIC_ACQUIRE);
    if (!pending || pending == gVerts.done)
        return;
    if (!gVerts.ready) {
        if (gCap.device_ready == 0)
            gCap.device_ready = prepare_device(queue) ? 1 : -1;
        gVerts.ready = gCap.device_ready > 0 && verts_prepare() ? 1 : -1;
    }
    if (gVerts.op == 0 || gVerts.ready < 0) {
        gVerts.done = pending;
        return;
    }
    void *cmd = gVerts.commands;
    struct {
        u32 type;
        const void *next;
        u32 flags;
        const void *inheritance;
    } begin = {42, 0, 1, 0};  // ONE_TIME_SUBMIT
    vk.begin(cmd, &begin);
    struct VkMemoryBarrier before = {46, 0, VK_ACCESS_MEMORY_READ | VK_ACCESS_MEMORY_WRITE,
                                     VK_ACCESS_TRANSFER_READ | VK_ACCESS_TRANSFER_WRITE};
    vk.barrier(cmd, VK_STAGE_ALL, VK_STAGE_TRANSFER, 0, 1, &before, 0, 0, 0, 0);
    u32 recorded = 0;
    gVerts.skipped = 0;
    for (u32 i = 0; i < gVerts.copy_count; i++) {
        // checked here, on the thread that records: a buffer destroyed after this is still alive for this frame
        if (!verts_alive(gVerts.copies[i].target, (u64)gVerts.copies[i].offset + gVerts.copies[i].length)) {
            gVerts.skipped++;
            continue;
        }
        u64 region[3];
        if (gVerts.op == 1) {
            region[0] = gVerts.copies[i].staging, region[1] = gVerts.copies[i].offset, region[2] = gVerts.copies[i].length;
            gVerts.copy_buffer(cmd, gVerts.buffer, gVerts.copies[i].target, 1, region);
        } else {
            region[0] = gVerts.copies[i].offset, region[1] = gVerts.copies[i].staging, region[2] = gVerts.copies[i].length;
            gVerts.copy_buffer(cmd, gVerts.copies[i].target, gVerts.buffer, 1, region);
        }
        recorded++;
    }
    struct VkMemoryBarrier after = {46, 0, VK_ACCESS_TRANSFER_WRITE,
                                    gVerts.op == 1 ? VK_ACCESS_MEMORY_READ | VK_ACCESS_MEMORY_WRITE : VK_ACCESS_HOST_READ};
    vk.barrier(cmd, VK_STAGE_TRANSFER, gVerts.op == 1 ? VK_STAGE_ALL : VK_STAGE_HOST, 0, 1, &after, 0, 0, 0, 0);
    vk.end(cmd);
    if (!recorded) {
        verts_fail("buffer gone or too small");
        gVerts.done = pending;
        return;
    }
    struct VkSubmitInfo submit = {4, 0, 0, 0, 0, 1, &cmd, 0, 0};
    if (vk.submit(queue, 1, &submit, gVerts.fence)) {
        verts_fail("submit failed");
        gVerts.done = pending;
        return;
    }
    gVerts.busy = pending;
}

// VMA (the renderer's allocator, which makes model buffers) keeps its own copy of the buffer functions in its
// VmaVulkanFunctions, made when the device came up: vkBindBufferMemory, then 3 others, vkCreateBuffer and
// vkDestroyBuffer side by side, the *2KHR binds a few after. Found by scanning private memory for that pattern, read
// through ReadProcessMemory because another thread can free a region while it is scanned.
static u32 verts_scan(uptr create, uptr destroy, uptr bind, uptr bind2) {
    struct {
        u64 base, allocation_base;
        u32 allocation_protect, partition;
        u64 size;
        u32 state, protect, type, pad;
    } info;
    static uptr chunk[8192 + 16];
    u32 swapped = 0;
    for (uptr at = 0x10000; at < 0x7fffffff0000ull; at += info.size) {
        if (!VirtualQuery((const void *)at, &info, sizeof(info)) || !info.size)
            break;
        if (info.state != 0x1000 || info.type != 0x20000 || info.protect != 0x04)  // committed private read/write
            continue;
        for (uptr from = info.base; from < info.base + info.size; from += 8192 * 8) {
            u64 want = info.base + info.size - from, got = 0;
            if (want > sizeof(chunk))
                want = sizeof(chunk);
            if (!ReadProcessMemory(GetCurrentProcess(), (const void *)from, chunk, want, &got) || got < 64)
                continue;
            u64 words = got / 8;
            for (u64 k = 4; k + 12 < words && k < 8192 + 4; k++) {
                if (chunk[k] != create || chunk[k + 1] != destroy || chunk[k - 4] != bind)
                    continue;
                uptr *p = (uptr *)from + k;
                for (int j = 2; j < 12; j++)
                    if (bind2 && chunk[k + j] == bind2)
                        __atomic_store_n(&p[j], (uptr)bind2_hook, __ATOMIC_RELEASE);
                __atomic_store_n(&p[-4], (uptr)bind_hook, __ATOMIC_RELEASE);
                __atomic_store_n(&p[1], (uptr)destroy_buffer_hook, __ATOMIC_RELEASE);
                __atomic_store_n(&p[0], (uptr)create_buffer_hook, __ATOMIC_RELEASE);
                swapped++;
            }
        }
    }
    return swapped;
}

// Buffers VMA made before this ran stay unknown, so it runs before the add-on spawns a model it will rewrite.
static u32 verts_hook_vma(void) {
    if (!gVerts.create_value || !gVerts.bind2)
        return 0;
    u32 swapped = verts_scan(gVerts.create_value, gVerts.destroy_value, gVerts.bind_value, gVerts.bind2_value);
    if (!swapped && gCap.device) {
        // VMA may hold the device's own entries (vkGetDeviceProcAddr) rather than the loader's exports
        uptr create = (uptr)vk.get_device_proc(gCap.device, "vkCreateBuffer");
        uptr destroy = (uptr)vk.get_device_proc(gCap.device, "vkDestroyBuffer");
        uptr bind = (uptr)vk.get_device_proc(gCap.device, "vkBindBufferMemory");
        uptr bind2 = (uptr)vk.get_device_proc(gCap.device, "vkBindBufferMemory2KHR");
        if (create && destroy && bind && create != gVerts.create_value)
            swapped = verts_scan(create, destroy, bind, bind2);
    }
    gVerts.vma_slots += swapped;
    return swapped;
}

static void install_verts(uptr data, u64 size, HANDLE loader) {
    uptr create = (uptr)GetProcAddress(loader, "vkCreateBuffer"), destroy = (uptr)GetProcAddress(loader, "vkDestroyBuffer");
    uptr bind = (uptr)GetProcAddress(loader, "vkBindBufferMemory"), bind2 = (uptr)GetProcAddress(loader, "vkBindBufferMemory2");
    if (!bind || !bind2)
        return log_line("verts: vulkan-1.dll lacks the bind functions");
    gVerts.bind = (VkBindBufferMemory)bind;
    gVerts.bind2 = (VkBindBuffers2)bind2;
    gVerts.bind_value = bind;
    gVerts.bind2_value = bind2;
    // the renderer's own binds, when it has them in its table (optional: VMA does most)
    void *unused;
    swap_slot(data, size, bind, (void *)bind_hook, &unused);
    swap_slot(data, size, bind2, (void *)bind2_hook, &unused);
    // both or neither: a buffer destroyed behind the table's back could be written after it is gone
    if (!create || !destroy || !swap_slot(data, size, destroy, (void *)destroy_buffer_hook, (void **)&gVerts.destroy_buffer))
        return log_line("verts: renderer's vkDestroyBuffer slot not found");
    if (!swap_slot(data, size, create, (void *)create_buffer_hook, (void **)&gVerts.create_buffer))
        return log_line("verts: renderer's vkCreateBuffer slot not found");
    gVerts.create_value = create;
    gVerts.destroy_value = destroy;
    log_line("verts: buffer hooks installed");
}

// A request that timed out stays pending and still runs on a later present, reading copies[] and the staging
// bytes then: nothing may rewrite them before it has (2026-12-01: torn copy lists wrote one mesh's bytes into
// another's buffer, huge triangles across animation renders).
static int verts_settle(void) {
    for (int t = 0; t < 1000 && __atomic_load_n(&gVerts.done, __ATOMIC_ACQUIRE) != gVerts.pending; t++)
        Sleep(1);
    return __atomic_load_n(&gVerts.done, __ATOMIC_ACQUIRE) == gVerts.pending;
}

static int verts_run(u32 op) {
    u32 request = gVerts.pending + 1;
    gVerts.op = op;
    __atomic_store_n(&gVerts.pending, request, __ATOMIC_RELEASE);
    for (int t = 0; t < 1000 && __atomic_load_n(&gVerts.done, __ATOMIC_ACQUIRE) != request; t++)
        Sleep(1);
    return gVerts.done == request;
}

// Always mapped afresh: an add-on that reconnects makes a new file under the same name.
static int verts_map(const u8 *path, u64 size) {
    if (gVerts.view)
        UnmapViewOfFile(gVerts.view);
    if (gVerts.mapping)
        CloseHandle(gVerts.mapping);
    gVerts.view = 0;
    gVerts.mapping = 0;
    gVerts.view_size = 0;
    if (gVerts.file)
        CloseHandle(gVerts.file);
    {
        WCHAR wide[300];
        gVerts.file = MultiByteToWideChar(65001, 0, (const char *)path, -1, wide, 290) > 0
                          ? CreateFileW(wide, 0x80000000, 7, 0, 3, 0x80, 0)  // GENERIC_READ, OPEN_EXISTING
                          : 0;
        if (gVerts.file == (HANDLE)-1)
            gVerts.file = 0;
    }
    if (!gVerts.file || !size)
        return 0;
    gVerts.mapping = CreateFileMappingW(gVerts.file, 0, 2, (DWORD)(size >> 32), (DWORD)size, 0);  // PAGE_READONLY
    gVerts.view = gVerts.mapping ? MapViewOfFile(gVerts.mapping, 4, 0, 0, size) : 0;           // FILE_MAP_READ
    gVerts.view_size = gVerts.view ? size : 0;
    return gVerts.view != 0;
}

static int dx_verts_request(u32 op, const u8 *packet, u32 n, u8 *reply);
static u32 dx_verts_hooked(void);

// Net thread. "DLRV" op u32, then:
// 1 find (size u64 [, slack u64]) -> "DLRV", count, live count, up to 128 x (handle u64, size u64 | usage << 40)
// 2 write (handle u64, offset u32, bytes...) / 3 read (handle u64, offset u32, length u32)
// 4 hook VMA's copies -> "DLRV", swapped now, swapped in total
// 5 vertex file (size u64, path UTF-8 [256]): the add-on's shared file, mapped read-only
// 6 upload (count u32, count x (handle u64, offset u32, length u32, file offset u64)): file ranges into buffers
// 2, 3, 5, 6 -> "DLRV", state (0 done, 1 timed out: a write still lands on a later present, 2 refused, 3 busy: an
// earlier request is still waiting for a present, nothing was taken), length or skipped copies, then the bytes
// read or a message[64]. Writes and reads wait for the GPU (one present, <= 1 s).
static int verts_request(const u8 *packet, u32 n, u8 *reply) {
    u32 op = *(const u32 *)(packet + 4);
    memcpy(reply, "DLRV", 4);
    if (op == 1 && n >= 16) {
        u64 want = *(const u64 *)(packet + 8), slack = n >= 24 ? *(const u64 *)(packet + 16) : 0;
        u32 found = 0;
        verts_lock();
        for (u32 i = 0; i < gVerts.count && found < 128; i++)
            if (gVerts.live[i].size >= want && gVerts.live[i].size <= want + slack) {
                *(u64 *)(reply + 12 + 16 * found) = gVerts.live[i].handle;
                *(u64 *)(reply + 20 + 16 * found++) = gVerts.live[i].size | (u64)gVerts.live[i].usage << 40;
            }
        *(u32 *)(reply + 8) = gVerts.count;
        verts_unlock();
        *(u32 *)(reply + 4) = found;
        return 12 + 16 * found;
    }
    if (op == 4 && gCap.backend == 2) {
        *(u32 *)(reply + 4) = *(u32 *)(reply + 8) = dx_verts_hooked();
        return 12;
    }
    if (op == 4) {
        *(u32 *)(reply + 4) = verts_hook_vma();
        *(u32 *)(reply + 8) = gVerts.vma_slots;
        return 12;
    }
    u32 *state = (u32 *)(reply + 4), *length = (u32 *)(reply + 8);
    char *message = (char *)reply + 12;
    *length = 0;
    *state = 2;
    memset(message, 0, 64);
    if (op == 5 && n >= 16 + 256) {
        u8 path[257];
        memcpy(path, packet + 16, 256);
        path[256] = 0;
        if (verts_map(path, *(const u64 *)(packet + 8)))
            *state = 0;
        else
            memcpy(message, "could not map the vertex file", 30);
        return 12 + 64;
    }
    if ((op == 2 || op == 3 || op == 6) && !verts_settle()) {
        *state = 3;
        memcpy(message, "busy", 5);
        return 12 + 64;
    }
    if (gCap.backend == 2)
        return dx_verts_request(op, packet, n, reply);
    if (!gVerts.create_buffer || !gCap.device) {
        memcpy(message, "no device yet", 14);
        return 12 + 64;
    }
    u32 count = 0;
    u64 staged = 0;
    if (op == 2 || op == 3) {
        u32 len = op == 2 ? n - 20 : n >= 24 ? *(const u32 *)(packet + 20) : 0;
        if (n < 20 || !len || len > 4096) {
            memcpy(message, "bad length", 11);
            return 12 + 64;
        }
        gVerts.copies[0].target = *(const u64 *)(packet + 8);
        gVerts.copies[0].offset = *(const u32 *)(packet + 16);
        gVerts.copies[0].length = len;
        gVerts.copies[0].staging = 0;
        count = 1;
    } else if (op == 6 && n >= 12) {
        count = *(const u32 *)(packet + 8);
        if (!count || count > VERT_COPIES || n < 12 + 24 * count) {
            memcpy(message, "bad copy list", 14);
            return 12 + 64;
        }
        for (u32 i = 0; i < count; i++) {
            const u8 *c = packet + 12 + 24 * i;
            u64 from = *(const u64 *)(c + 16);
            u32 len = *(const u32 *)(c + 12);
            if (!gVerts.view || from + len > gVerts.view_size || staged + len > VERT_STAGING) {
                memcpy(message, "copy outside the vertex file or too big", 40);
                return 12 + 64;
            }
            gVerts.copies[i].target = *(const u64 *)c;
            gVerts.copies[i].offset = *(const u32 *)(c + 8);
            gVerts.copies[i].length = len;
            gVerts.copies[i].staging = staged;
            staged += (len + 15) & ~15u;
        }
    } else {
        memcpy(message, "refused", 8);
        return 12 + 64;
    }
    gVerts.message[0] = 0;
    gVerts.copy_count = 0;
    if (!gVerts.mapped && !verts_run(0)) {
        *state = 1;
        memcpy(message, "timed out (setup)", 18);
        return 12 + 64;
    }
    if (!gVerts.mapped) {
        memcpy(message, gVerts.message[0] ? gVerts.message : "no staging buffer", 63);
        return 12 + 64;
    }
    if (op == 2)
        memcpy(gVerts.mapped, packet + 20, gVerts.copies[0].length);
    for (u32 i = 0; op == 6 && i < count; i++)
        fast_copy(gVerts.mapped + gVerts.copies[i].staging, gVerts.view + *(const u64 *)(packet + 12 + 24 * i + 16),
                  gVerts.copies[i].length);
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
        memcpy(reply + 12, gVerts.mapped, *length);
        return 12 + *length;
    }
    return 12 + 64;
}
