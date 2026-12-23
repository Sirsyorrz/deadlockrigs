// SPDX-License-Identifier: GPL-3.0-or-later
// Deadlock camera bridge for the Blender render engine (addon/gamerender.py).
//
// Deployed as server.dll in the -insecure session's mounted overlay (dlsession.py), next to the cvar unlocker
// renamed dlr_unlocker.dll: CreateInterface forwards to it. A worker thread hooks the client's main
// CViewRender::SetUpView and, while Blender sends camera packets over UDP 127.0.0.1:BRIDGE_PORT, replaces the view's
// eye, angles and FOV after the game has set it up. The player's hero is left where it is.
//
// Addresses and layouts are checked against the loaded client.dll and tier0.dll before anything is written; a build
// that doesn't match leaves the game untouched.
//
// Freestanding (no CRT): build.sh links it with clang + lld-link against import libs made from the .def files.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;
typedef int i32;
typedef short i16;
typedef u64 uptr;
typedef void *HANDLE;
typedef int BOOL;
typedef u32 DWORD;
typedef unsigned short WCHAR;

#define WINAPI __stdcall
#define IMPORT __declspec(dllimport)
#define EXPORT __declspec(dllexport)

IMPORT HANDLE WINAPI GetModuleHandleW(const WCHAR *);
IMPORT DWORD WINAPI GetModuleFileNameW(HANDLE, WCHAR *, DWORD);
IMPORT DWORD WINAPI GetFileAttributesW(const WCHAR *);
IMPORT HANDLE WINAPI LoadLibraryExW(const WCHAR *, HANDLE, DWORD);
IMPORT void *WINAPI GetProcAddress(HANDLE, const char *);
IMPORT HANDLE WINAPI CreateThread(void *, u64, DWORD(WINAPI *)(void *), void *, DWORD, DWORD *);
IMPORT BOOL WINAPI CloseHandle(HANDLE);
IMPORT void WINAPI Sleep(DWORD);
IMPORT BOOL WINAPI VirtualProtect(void *, u64, DWORD, DWORD *);
IMPORT void *WINAPI VirtualAlloc(void *, u64, DWORD, DWORD);
IMPORT BOOL WINAPI VirtualFree(void *, u64, DWORD);
IMPORT BOOL WINAPI FlushInstructionCache(HANDLE, const void *, u64);
IMPORT HANDLE WINAPI GetCurrentProcess(void);
IMPORT WCHAR *WINAPI GetCommandLineW(void);
IMPORT HANDLE WINAPI CreateFileW(const WCHAR *, DWORD, DWORD, void *, DWORD, DWORD, HANDLE);
IMPORT BOOL WINAPI WriteFile(HANDLE, const void *, DWORD, DWORD *, void *);
IMPORT BOOL WINAPI ReadFile(HANDLE, void *, DWORD, DWORD *, void *);
IMPORT BOOL WINAPI QueryPerformanceCounter(i64 *);
IMPORT BOOL WINAPI QueryPerformanceFrequency(i64 *);
IMPORT BOOL WINAPI ReadProcessMemory(HANDLE, const void *, void *, u64, u64 *);
IMPORT int WINAPI MultiByteToWideChar(u32, DWORD, const char *, int, WCHAR *, int);
IMPORT HANDLE WINAPI CreateFileMappingW(HANDLE, void *, DWORD, DWORD, DWORD, const WCHAR *);
IMPORT BOOL WINAPI GetFileSizeEx(HANDLE, i64 *);
IMPORT void *WINAPI MapViewOfFile(HANDLE, DWORD, DWORD, DWORD, u64);

typedef u64 SOCKET;
struct sockaddr_in {
    u16 family;
    u16 port;
    u32 addr;
    u8 zero[8];
};
IMPORT int WINAPI WSAStartup(u16, void *);
IMPORT SOCKET WINAPI socket(int, int, int);
IMPORT int WINAPI bind(SOCKET, const void *, int);
IMPORT int WINAPI recvfrom(SOCKET, char *, int, int, void *, int *);
IMPORT int WINAPI sendto(SOCKET, const char *, int, int, const void *, int);

int _fltused = 0;

void *memcpy(void *dst, const void *src, u64 n) {
    u8 *d = dst;
    const u8 *s = src;
    while (n--)
        *d++ = *s++;
    return dst;
}

void *memset(void *dst, int c, u64 n) {
    u8 *d = dst;
    while (n--)
        *d++ = (u8)c;
    return dst;
}

#define BRIDGE_PORT 29001

// Addresses come from byte signatures (signatures.h, made by sigscan.py) and RTTI names, so a game update that only
// moves code keeps working; the structure offsets below are still client 6861's and are checked where they can be.
#include "signatures.h"
static uptr gSetup, gCaller, gSetupDelegate, gSkeleton, gSceneBounds, gEntityList, gViewVtable, gPawnVtable;
static uptr gClientGlobals;  // client.dll's CGlobalVarsBase pointer variable
static const u8 kSetupPrologue[32] = {0x48, 0x89, 0x5c, 0x24, 0x08, 0x48, 0x89, 0x74, 0x24, 0x10, 0x57,
                                      0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0xf1, 0xc6, 0x81, 0x30, 0x13,
                                      0x00, 0x00, 0x01, 0xb9, 0xff, 0xff, 0xff, 0xff, 0xe8, 0x3d};
// The first 15 bytes are whole instructions without RIP-relative operands: safe to relocate.
#define STOLEN 15

// CSkeletonInstance routine that builds the world-space bones for a bone mask (this = scene node, edx = mask) and
// writes the pose buffer. Found by trapping writes to a prop's pose buffer; runs on tier0 job threads after
// SetUpView, ~30 callers.
static const u8 kSkeletonPrologue[16] = {0x48, 0x89, 0x4c, 0x24, 0x08, 0x55, 0x53, 0x56,
                                         0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41};
#define ENTRY_STOLEN 5  // skeleton: mov [rsp+8], rcx; scene bounds: mov [rsp+0x10], rdi

// CViewSetup fields, relative to the SetUpView object + 0x10. SetUpView's delegate writes the game's eye to the
// origin, aux origin and extra origin and its angles to the angles and aux angles (resolve_camera_copy checks it).
#define VIEW_WIDTH 0x430
#define VIEW_HEIGHT 0x438
#define VIEW_FOV 0x498
#define VIEW_ORIGIN 0x4a0
#define VIEW_ANGLES 0x4b8
#define VIEW_ASPECT 0x4d4
#define VIEW_FLAGS 0x551
#define VIEW_AUX_ORIGIN 0x554
#define VIEW_AUX_ANGLES 0x560
#define VIEW_EXTRA_ORIGIN 0x56c
#define DELEGATE_SCAN 0x300

typedef void(__fastcall *AngleVectors)(const float *, float *, float *, float *);
typedef void(__fastcall *SetupFn)(void *, uptr);
typedef u64(__fastcall *SkeletonFn)(uptr, u64, u64, u64);
typedef void(__fastcall *BoundsFn)(uptr);
typedef void *(*Factory)(const char *, int *);

// SetUpView's global copy of the camera (culling, audio and effects read it).
static struct {
    uptr origin, angles, forward, right, up;
    AngleVectors basis;
} gCache;
#define SETUP_SCAN 0xd0

static HANDLE gModule;
static uptr gClient;
static SetupFn gOriginal;
static SkeletonFn gSkeletonOriginal;
static BoundsFn gBoundsOriginal;
static Factory gUnlockerFactory;
static uptr gServer;  // the game's own server.dll
static volatile long gStarted;
static HANDLE gLog = (HANDLE)-1;

// Latest command from Blender, published with a sequence lock (odd while writing).
struct Command {
    char magic[4];  // "DLRC"
    u32 seq;
    u32 flags;      // bit 0: override the camera
    float origin[3];
    float angles[3];  // pitch yaw roll, degrees
    float fov;        // written to the view's fov field as is (0 = keep the game's)
    float aspect;     // 0 = keep
};
#define FLAG_OVERRIDE 1u
static volatile u32 gLock;
static struct Command gCommand;
// Blender pings at least once a second; after RELEASE_AFTER seconds of silence the game gets its camera back (a
// closed or crashed Blender must not leave the game stuck on its last view).
#define RELEASE_AFTER 3
static volatile i64 gLastPacket;
static i64 gFrequency;

struct Status {
    char magic[4];  // "DLRS"
    u32 version;
    u32 state;  // 0 starting, 1 hooked, 2 refused (see message)
    u32 views;  // main views seen
    u32 applied_seq;
    i32 width, height;
    float game_origin[3];
    float game_angles[3];
    float game_fov;
    float game_aspect;
    char message[96];
};
// version 3: game settings (DLRG); 4: entity bones (DLRQ)
static struct Status gStatus = {{'D', 'L', 'R', 'S'}, 4};

static void wcopy(WCHAR *dst, const WCHAR *src) {
    while ((*dst++ = *src++))
        ;
}

static u64 slen(const char *s) {
    u64 n = 0;
    while (s[n])
        n++;
    return n;
}

static void log_line(const char *text) {
    DWORD written;
    if (gLog != (HANDLE)-1) {
        WriteFile(gLog, text, (DWORD)slen(text), &written, 0);
        WriteFile(gLog, "\r\n", 2, &written, 0);
    }
}

static void set_message(const char *text) {
    u64 n = slen(text);
    if (n > sizeof(gStatus.message) - 1)
        n = sizeof(gStatus.message) - 1;
    memcpy(gStatus.message, text, n);
    gStatus.message[n] = 0;
    log_line(text);
}

static void beside_module(WCHAR *out, const WCHAR *name) {
    DWORD n = GetModuleFileNameW(gModule, out, 512);
    while (n && out[n - 1] != '\\' && out[n - 1] != '/')
        n--;
    wcopy(out + n, name);
}

// The game's own server.dll: this file sits at <game>\\citadel\\<overlay>\\bin\\win64\\server.dll.
static void game_server_dll(WCHAR *out) {
    DWORD n = GetModuleFileNameW(gModule, out, 512);
    for (int up = 0; up < 4; up++) {  // file name, win64, bin, overlay
        while (n && out[n - 1] != '\\' && out[n - 1] != '/')
            n--;
        if (up < 3 && n)
            n--;
    }
    static const WCHAR tail[] = {'b', 'i', 'n', '\\', 'w', 'i', 'n', '6', '4', '\\', 's', 'e', 'r', 'v', 'e', 'r', '.',
                                 'd', 'l', 'l', 0};
    wcopy(out + n, tail);
}

// Whether a resource the add-on writes (game path, no _c) is on disk in the overlay (<overlay>\\bin\\win64 holds
// this file).
static int overlay_has(const char *path) {
    WCHAR full[768];
    DWORD n = GetModuleFileNameW(gModule, full, 512);
    for (int up = 0; up < 3; up++) {  // file name, win64, bin
        while (n && full[n - 1] != '\\' && full[n - 1] != '/')
            n--;
        if (up < 2 && n)
            n--;
    }
    for (const char *c = path; *c && n < 760; c++)
        full[n++] = *c == '/' ? '\\' : (WCHAR)(u8)*c;
    full[n++] = '_';
    full[n++] = 'c';
    full[n] = 0;
    return GetFileAttributesW(full) != 0xffffffffu;
}

// The bridge writes into the game's memory: it only ever starts in an -insecure (no VAC) process. Matched as a
// whole argument, so "-insecure_x" or a path containing it doesn't count.
static int has_insecure(void) {
    const WCHAR *cmd = GetCommandLineW();
    static const char want[] = "-insecure";
    for (const WCHAR *p = cmd; *p; p++) {
        if (p != cmd && p[-1] != ' ' && p[-1] != '\t' && p[-1] != '"')
            continue;
        int i = 0;
        while (want[i] && p[i] == (WCHAR)want[i])
            i++;
        if (!want[i] && (p[i] == 0 || p[i] == ' ' || p[i] == '\t' || p[i] == '"'))
            return 1;
    }
    return 0;
}

static int bytes_equal(const u8 *a, const u8 *b, u64 n) {
    for (u64 i = 0; i < n; i++)
        if (a[i] != b[i])
            return 0;
    return 1;
}

static int count_pattern(const u8 *code, u64 size, const u8 *pattern, const u8 *mask, u64 length, u64 *at) {
    int found = 0;
    for (u64 i = 0; i + length <= size; i++) {
        u64 j = 0;
        while (j < length && (!mask[j] || code[i + j] == pattern[j]))
            j++;
        if (j == length) {
            if (!found)
                *at = i;
            found++;
        }
    }
    return found;
}

static int section_range(uptr module, const char *name, uptr *base, u64 *size) {
    u32 pe = *(u32 *)(module + 0x3c);
    u16 sections = *(u16 *)(module + pe + 6);
    u16 optional = *(u16 *)(module + pe + 20);
    const u8 *s = (const u8 *)(module + pe + 24 + optional);
    for (u16 i = 0; i < sections; i++, s += 40) {
        if (bytes_equal(s, (const u8 *)name, slen(name)) && !s[slen(name)]) {
            *base = module + *(u32 *)(s + 12);
            *size = *(u32 *)(s + 8);
            return 1;
        }
    }
    return 0;
}

static int within(uptr value, u64 bytes, uptr base, u64 length) {
    return value >= base && bytes <= length && value - base <= length - bytes;
}

// The one place in the module's .text a signature matches (0 if none or several), resolved per its kind.
static uptr find_signature(uptr module, const u8 *pattern, const u8 *mask, u64 length, u64 delta, int kind) {
    uptr text;
    u64 text_size, at;
    if (!section_range(module, ".text", &text, &text_size) ||
        count_pattern((const u8 *)text, text_size, pattern, mask, length, &at) != 1)
        return 0;
    uptr hit = text + at + delta;
    return kind ? (uptr)((i64)hit + 4 + *(const i32 *)hit) : hit;
}
#define SIGNATURE(module, name) \
    find_signature(module, kSig##name, kSig##name##Mask, sizeof(kSig##name), SIG_##name##_DELTA, SIG_##name##_KIND)

// The primary vtable of a class by its MSVC RTTI name (".?AVCViewRender@@"): type descriptor (name at +16) <-
// complete object locator (signature 1, offset 0, type descriptor RVA at +12, its own RVA at +20) <- the qword
// just before the vtable.
static uptr rtti_vtable(uptr module, const char *name) {
    uptr data, rdata;
    u64 data_size, rdata_size, n = slen(name) + 1;
    if (!section_range(module, ".data", &data, &data_size) || !section_range(module, ".rdata", &rdata, &rdata_size))
        return 0;
    uptr descriptor = 0;
    for (u64 i = 16; i + n <= data_size; i += 8)
        if (bytes_equal((const u8 *)(data + i), (const u8 *)name, n)) {
            descriptor = data + i - 16;
            break;
        }
    if (!descriptor)
        return 0;
    u32 td = (u32)(descriptor - module);
    uptr locator = 0;
    for (u64 i = 0; i + 24 <= rdata_size; i += 4) {
        const u32 *col = (const u32 *)(rdata + i);
        if (col[3] == td && col[0] == 1 && col[1] == 0 && col[5] == (u32)(rdata + i - module)) {
            locator = rdata + i;
            break;
        }
    }
    if (!locator)
        return 0;
    for (u64 i = 0; i + 16 <= rdata_size; i += 8)
        if (*(const uptr *)(rdata + i) == locator)
            return rdata + i + 8;
    return 0;
}

static int resolve_client(void) {
    gSetup = SIGNATURE(gClient, SETUP);
    gCaller = SIGNATURE(gClient, CALLER);
    gSetupDelegate = SIGNATURE(gClient, SETUP_DELEGATE);
    gSkeleton = SIGNATURE(gClient, SKELETON);
    gSceneBounds = SIGNATURE(gClient, SCENE_BOUNDS);
    gEntityList = SIGNATURE(gClient, ENTITY_LIST);
    gClientGlobals = SIGNATURE(gClient, CLIENT_GLOBALS);
    gViewVtable = rtti_vtable(gClient, ".?AVCViewRender@@");
    gPawnVtable = rtti_vtable(gClient, ".?AVC_CitadelPlayerPawn@@");
    // SetUpView's first STOLEN bytes are relocated as they are: they must be the known instructions.
    return gSetup && gCaller && gSetupDelegate && gViewVtable &&
           bytes_equal((const u8 *)gSetup, kSetupPrologue, 30);
}

// The delegate stores the eye and angles with movsd [rbp+field], xmm1 (f2 0f 11 8d disp32).
static int delegate_writes(u32 field) {
    const u8 *code = (const u8 *)gSetupDelegate;
    for (u64 i = 0; i + 8 <= DELEGATE_SCAN; i++)
        if (code[i] == 0xf2 && code[i + 1] == 0x0f && code[i + 2] == 0x11 && code[i + 3] == 0x8d &&
            *(const u32 *)(code + i + 4) == field)
            return 1;
    return 0;
}

// A RIP-relative operand at `at` that ends its instruction (lea, movsd/mov stores without an immediate).
static uptr rip_operand(const u8 *at) {
    return (uptr)((i64)(uptr)at + 4 + *(const i32 *)at);
}

static int rip_refers(const u8 *code, u64 size, uptr target) {
    for (u64 i = 0; i + 4 <= size; i++)
        if (rip_operand(code + i) == target)
            return 1;
    return 0;
}

// SetUpView passes the copy's forward, right and up vectors to AngleVectors (lea rdx / r8 / r9 just before the call),
// and stores the eye and angles 32 and 16 bytes before forward.
static int resolve_camera_copy(void) {
    uptr data, text;
    u64 data_size, text_size;
    if (!section_range(gClient, ".data", &data, &data_size) || !section_range(gClient, ".text", &text, &text_size))
        return 0;
    if (!delegate_writes(VIEW_ORIGIN) || !delegate_writes(VIEW_AUX_ORIGIN) || !delegate_writes(VIEW_EXTRA_ORIGIN) ||
        !delegate_writes(VIEW_ANGLES) || !delegate_writes(VIEW_AUX_ANGLES))
        return 0;
    uptr basis = SIGNATURE(gClient, ANGLE_VECTORS);
    const u8 *code = (const u8 *)gSetup;
    u64 call = 0;
    for (u64 i = 48; i + 5 <= SETUP_SCAN && !call; i++)
        if (code[i] == 0xe8 && basis && rip_operand(code + i + 1) == basis)
            call = i;
    if (!call)
        return 0;
    gCache.forward = gCache.right = gCache.up = 0;
    for (u64 i = call - 48; i < call; i++) {
        u8 rex = code[i], op = code[i + 1], modrm = code[i + 2];
        if (op != 0x8d)
            continue;
        if (rex == 0x48 && modrm == 0x15)
            gCache.forward = rip_operand(code + i + 3);
        else if (rex == 0x4c && modrm == 0x05)
            gCache.right = rip_operand(code + i + 3);
        else if (rex == 0x4c && modrm == 0x0d)
            gCache.up = rip_operand(code + i + 3);
    }
    gCache.origin = gCache.forward - 32;
    gCache.angles = gCache.forward - 16;
    if (!gCache.forward || gCache.right != gCache.forward + 16 || gCache.up != gCache.forward + 32 ||
        gCache.origin % 4 || !within(gCache.origin, 76, data, data_size) || !within(basis, 32, text, text_size) ||
        !rip_refers(code + call, SETUP_SCAN - call, gCache.origin) ||
        !rip_refers(code + call, SETUP_SCAN - call, gCache.angles))
        return 0;
    gCache.basis = (AngleVectors)basis;
    return 1;
}

// Entities. CEntityIdentity (the entity list's 512-entry chunks): entity at +0, handle at +0x10, 0x70 bytes, as the
// schema has it; the entity points back to it at +0x10. Scene node fields match schema_detailed_class_layout; the
// model state was found at node+0x140 in memory (its model name at +0x1e8), not the schema's 0x120.
#define IDENTITY_STRIDE 0x70
#define IDENTITY_HANDLE 0x10
#define ENTITY_IDENTITY 0x10
#define ENTITY_SCENE_NODE 0x330  // C_BaseEntity::m_pGameSceneNode
#define NODE_OWNER 0x30          // CGameSceneNode::m_pOwner
#define NODE_ABS_ORIGIN 0xc8     // CGameSceneNode::m_vecAbsOrigin
#define NODE_MODEL_STATE 0x140
// Found in memory (client 6864): node+0x218 -> render link {+0x10 node, +0x20 CSceneObject}; the scene object's
// world matrix3x4 (row-major, scale folded in) at +0x30 is what the renderer draws. The game rewrites it only when
// the node moves, so a write after its update holds for the frame.
#define NODE_RENDER_LINK 0x218
#define LINK_NODE 0x10
#define LINK_SCENE_OBJECT 0x20
#define SCENE_OBJECT_MATRIX 0x30
#define STATE_BONES 0x80         // world space pose: float pos[3], scale, quat xyzw per bone (32 bytes)
#define STATE_BONE_COUNT 0x90
#define STATE_MODEL_NAME 0xa8    // CModelState::m_ModelName (char *)
#define STATE_MODEL 0xa0         // handle: points at the CModel pointer
#define MODEL_BONE_COUNT 0x160
#define MODEL_BONE_NAMES 0x168   // char *[]
#define MODEL_BONE_PARENTS 0x180 // int16[]
#define MODEL_INV_BIND 0x210     // model space inverse bind, 32-byte entries like the pose buffer
#define BIND_CHUNK 256
#define MAX_BONES 1024
#define POSE_SLOTS 256  // status version 2 on; version 1 bridges had 32

static int safe_read(uptr address, void *out, u64 size) {
    u64 done = 0;
    return address > 0x10000 && ReadProcessMemory(GetCurrentProcess(), (const void *)address, out, size, &done) &&
           done == size;
}

static int contains(const char *text, const char *part) {
    for (; *text; text++) {
        u64 i = 0;
        while (part[i] && text[i] == part[i])
            i++;
        if (!part[i])
            return 1;
    }
    return 0;
}

// A slot binds one model entity to a pose sent from Blender. The net thread resolves and fills it; the hook copies
// the pose into the entity's pose buffer every frame. Slots are guarded by a seqlock like the camera command.
struct Slot {
    volatile u32 lock;
    u32 active;
    u32 transform;  // pose[0] is the entity's whole transform (models without bones), written to its scene object
    u32 entity_index;
    uptr node;
    uptr object;  // transform slots: the scene object last placed
    u32 count;
    float pose[MAX_BONES][8];
};
static struct Slot gSlots[POSE_SLOTS];

static int node_model(uptr node, char *name, u64 size) {
    uptr name_ptr;
    if (!safe_read(node + NODE_MODEL_STATE + STATE_MODEL_NAME, &name_ptr, 8) || !safe_read(name_ptr, name, size - 1))
        return 0;
    name[size - 1] = 0;
    return bytes_equal((const u8 *)name, (const u8 *)"models/", 7);
}

// The node is still entity `index`'s: a demo seek (full update) or a respawn makes the entity anew, and the old
// node's memory can still read like a model.
static int node_current(uptr node, u32 index) {
    uptr owner, identity, instance, scene;
    u32 handle;
    return safe_read(node + NODE_OWNER, &owner, 8) && owner && safe_read(owner + ENTITY_IDENTITY, &identity, 8) &&
           identity && safe_read(identity, &instance, 8) && instance == owner &&
           safe_read(owner + ENTITY_SCENE_NODE, &scene, 8) && scene == node &&
           safe_read(identity + IDENTITY_HANDLE, &handle, 4) && (handle & 0x7fff) == index;
}

static int claimed(uptr node, u32 except) {
    for (u32 i = 0; i < POSE_SLOTS; i++)
        if (i != except && gSlots[i].node == node && gSlots[i].active)
            return 1;
    return 0;
}

// Calls visit(context, node, index, model name) for every entity with a model. Player pawns: the local one is left
// out unless asked for by index (hiding it from shots), but in a demo every hero is one.
#define PAWNS_SKIP 0
#define PAWNS_WITH 1
#define PAWNS_ONLY 2
typedef int (*Visit)(void *, uptr, u32, const char *);
static void walk_entities(Visit visit, void *context, int pawns) {
    uptr list;
    if (!gEntityList || !safe_read(gEntityList, &list, 8) || !list)
        return;
    for (u32 chunk_index = 0; chunk_index < 0x40; chunk_index++) {
        uptr chunk;
        if (!safe_read(list + 8 * chunk_index, &chunk, 8) || !chunk)
            continue;
        for (u32 entry = 0; entry < 512; entry++) {
            uptr identity = chunk + IDENTITY_STRIDE * entry, instance, backlink, vtable, node, owner;
            u32 handle;
            char name[128];
            if (!safe_read(identity, &instance, 8) || !instance ||
                !safe_read(instance + ENTITY_IDENTITY, &backlink, 8) || backlink != identity ||
                !safe_read(instance, &vtable, 8) || (pawns == PAWNS_SKIP && vtable == gPawnVtable) ||
                (pawns == PAWNS_ONLY && vtable != gPawnVtable) ||
                !safe_read(instance + ENTITY_SCENE_NODE, &node, 8) || !node ||
                !safe_read(node + NODE_OWNER, &owner, 8) || owner != instance ||
                !safe_read(identity + IDENTITY_HANDLE, &handle, 4) || !node_model(node, name, sizeof(name)))
                continue;
            if (visit(context, node, handle & 0x7fff, name))
                return;
        }
    }
}

struct Find {
    const char *model;
    u32 wanted, slot, best_index;
    uptr best;
};

static int find_visit(void *context, uptr node, u32 index, const char *name) {
    struct Find *f = context;
    if (f->wanted ? index != f->wanted : (!contains(name, f->model) || claimed(node, f->slot) || index < f->best_index))
        return 0;
    f->best = node;
    f->best_index = index;
    return f->wanted != 0;
}

// Wanted entity index, or 0 for the newest unclaimed non-player entity whose model path contains `model`.
static uptr find_entity(const char *model, u32 wanted, u32 slot, u32 *index_out) {
    struct Find f = {model, wanted, slot, 0, 0};
    walk_entities(find_visit, &f, wanted ? PAWNS_WITH : PAWNS_SKIP);
    *index_out = f.best_index;
    return f.best;
}

#define LIST_MAX 4096  // Midtown in a demo has ~2800 model entities
struct List {
    const char *model;
    u32 count;
    u32 indices[LIST_MAX];
};

static int list_visit(void *context, uptr node, u32 index, const char *name) {
    struct List *l = context;
    (void)node;
    if (contains(name, l->model) && l->count < LIST_MAX)
        l->indices[l->count++] = index;
    return 0;
}

#define PAWN_MAX 64
#define NODE_ABS_ANGLES 0xd4  // CGameSceneNode::m_angAbsRotation
struct PawnState {
    u32 index;
    float origin[3], angles[3];
    char model[100];
};
struct Pawns {
    u32 count;
    struct PawnState pawns[PAWN_MAX];
};

static int pawn_visit(void *context, uptr node, u32 index, const char *name) {
    struct Pawns *p = context;
    if (p->count >= PAWN_MAX)
        return 1;
    struct PawnState *s = &p->pawns[p->count];
    if (!safe_read(node + NODE_ABS_ORIGIN, s->origin, 12) || !safe_read(node + NODE_ABS_ANGLES, s->angles, 12))
        return 0;
    s->index = index;
    memcpy(s->model, name, sizeof(s->model) - 1);
    s->model[sizeof(s->model) - 1] = 0;
    p->count++;
    return 0;
}

// Runs on the job threads right after the game has built a node's world-space bones, so the pose written here is
// what the renderer draws this frame. A torn copy (Blender updating the slot meanwhile) is redone at once.
// Models hidden by path prefix (the Map menu's NPC groups in a demo, where the server that removes them is missing:
// the client ignores a UTIL_Remove of a networked entity). Their bones get scale 0 each time the game builds them,
// so troopers and camps that spawn later are hidden at once. Entities bound to a slot (the add-on's own) are left.
// The bones also go to HIDE_FLOOR: the game fills attachments from them after the hook, so the model's particles
// (trooper sparks, medic glow) are emitted down there instead of where it stands. A fixed height, not a drop, so a
// node whose bones the game didn't rebuild since the last hook can't sink further.
#define HIDE_MAX 16
#define HIDE_TEXT 64
#define HIDE_FLOOR -12000.0f
static struct {
    volatile u32 count;
    char prefix[HIDE_MAX][HIDE_TEXT];
} gHide;

static int starts_with(const char *text, const char *prefix) {
    for (; *prefix; text++, prefix++)
        if (*text != *prefix)
            return 0;
    return 1;
}

static int hidden_model(uptr node) {
    u32 count = __atomic_load_n(&gHide.count, __ATOMIC_ACQUIRE);
    const char *name = *(const char **)(node + NODE_MODEL_STATE + STATE_MODEL_NAME);
    if (!count || !name)
        return 0;
    for (u32 i = 0; i < count && i < HIDE_MAX; i++)
        if (starts_with(name, gHide.prefix[i]))
            return 1;
    return 0;
}

static void hide_request(const u8 *packet, u32 n) {
    u32 count = *(const u32 *)(packet + 4);
    if (count > HIDE_MAX || n != 8 + count * HIDE_TEXT)
        return;
    __atomic_store_n(&gHide.count, 0, __ATOMIC_RELEASE);
    for (u32 i = 0; i < count; i++) {
        memcpy(gHide.prefix[i], packet + 8 + i * HIDE_TEXT, HIDE_TEXT);
        gHide.prefix[i][HIDE_TEXT - 1] = 0;
    }
    __atomic_store_n(&gHide.count, count, __ATOMIC_RELEASE);
}

static void pose_node(uptr node) {
    int bound = 0;
    for (u32 i = 0; i < POSE_SLOTS; i++) {
        struct Slot *slot = &gSlots[i];
        if (slot->node == node)
            bound = 1;
        if (slot->node != node || !slot->active || slot->transform)
            continue;
        uptr bones = *(uptr *)(node + NODE_MODEL_STATE + STATE_BONES);
        u32 game_count = *(u32 *)(node + NODE_MODEL_STATE + STATE_BONE_COUNT);
        if (!bones || game_count > MAX_BONES)
            return;
        u32 before, after = 0;
        do {
            before = slot->lock;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (before & 1)
                continue;
            u32 count = slot->count < game_count ? slot->count : game_count;
            if (!slot->active)
                return;
            memcpy((void *)bones, slot->pose, count * 32);
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            after = slot->lock;
        } while ((before & 1) || before != after);
        return;
    }
    if (!bound && hidden_model(node)) {
        float *bones = *(float **)(node + NODE_MODEL_STATE + STATE_BONES);
        u32 game_count = *(u32 *)(node + NODE_MODEL_STATE + STATE_BONE_COUNT);
        for (u32 i = 0; bones && i < game_count && i < MAX_BONES; i++) {
            bones[i * 8 + 2] = HIDE_FLOOR;
            bones[i * 8 + 3] = 0.0f;
        }
    }
}

// Solo (a render layer of one character): every model node whose entity isn't in the list draws folded to a point.
// The game skips rebuilding bones it thinks are current (a frozen clock), so a hidden node's own bones are kept and
// put back once it's shown again; the game rebuilding them meanwhile (any scale not 0) takes a new copy.
#define SOLO_MAX 64
#define SAVE_SLOTS 4096
#define SAVE_POOL (32u << 20)
#define SOLO_RESTORE_SECONDS 2
static struct {
    volatile u32 count;
    u32 index[SOLO_MAX];
} gSolo;
struct Saved {
    uptr node;
    float *bones;
    u32 count, capacity, shown;
};
static struct Saved gSaved[SAVE_SLOTS];
static volatile u32 gSaveLock, gSavedUsed, gSavedHidden;
static volatile i64 gSoloOnAt;
static u8 *gSavePool;
static u64 gSavePoolUsed;

// A transform slot's entity left out of the solo: drawn at scale 0 where it stands.
static void solo_matrix(u32 index, float m[12]) {
    u32 count = __atomic_load_n(&gSolo.count, __ATOMIC_ACQUIRE);
    if (!count)
        return;
    for (u32 i = 0; i < count && i < SOLO_MAX; i++)
        if (gSolo.index[i] == index)
            return;
    for (u32 row = 0; row < 3; row++)
        m[row * 4] = m[row * 4 + 1] = m[row * 4 + 2] = 0.0f;
}

static void solo_request(const u8 *packet, u32 n) {
    u32 count = *(const u32 *)(packet + 4);
    if (count > SOLO_MAX || n != 8 + count * 4)
        return;
    __atomic_store_n(&gSolo.count, 0, __ATOMIC_RELEASE);
    memcpy(gSolo.index, packet + 8, count * 4);
    __atomic_store_n(&gSolo.count, count, __ATOMIC_RELEASE);
}

static u32 node_index(uptr node) {
    uptr owner, identity;
    u32 handle;
    if (!safe_read(node + NODE_OWNER, &owner, 8) || !owner || !safe_read(owner + ENTITY_IDENTITY, &identity, 8) ||
        !identity || !safe_read(identity + IDENTITY_HANDLE, &handle, 4))
        return 0;
    return handle & 0x7fff;
}

static struct Saved *saved_entry(uptr node, int create) {
    u32 at = (u32)(((node >> 4) * 2654435761u) % SAVE_SLOTS);
    for (u32 i = 0; i < SAVE_SLOTS; i++, at = (at + 1) % SAVE_SLOTS) {
        if (gSaved[at].node == node)
            return &gSaved[at];
        if (!gSaved[at].node) {
            if (!create || gSavedUsed >= SAVE_SLOTS / 2)
                return 0;
            gSaved[at].node = node;
            gSaved[at].shown = 1;
            gSavedUsed++;
            return &gSaved[at];
        }
    }
    return 0;
}

static void solo_node(uptr node, int fresh) {
    u32 count = fresh ? __atomic_load_n(&gSolo.count, __ATOMIC_ACQUIRE) : 0;
    if (!count && !__atomic_load_n(&gSavedUsed, __ATOMIC_ACQUIRE))
        return;
    float *bones = *(float **)(node + NODE_MODEL_STATE + STATE_BONES);
    u32 n = *(u32 *)(node + NODE_MODEL_STATE + STATE_BONE_COUNT);
    if (!bones || !n || n > MAX_BONES)
        return;
    int keep = 1;
    if (count) {
        u32 index = node_index(node);
        keep = 0;
        for (u32 i = 0; i < count && i < SOLO_MAX && !keep; i++)
            keep = index && gSolo.index[i] == index;
    }
    i64 now;
    QueryPerformanceCounter(&now);
    if (count)
        gSoloOnAt = now;
    while (__atomic_exchange_n(&gSaveLock, 1, __ATOMIC_ACQUIRE))
        ;
    // Shown nodes are put back on their next frame; ones that never come back (removed entities) are let go.
    if (!count && (!gSavedHidden || now - gSoloOnAt > SOLO_RESTORE_SECONDS * gFrequency)) {
        if (gSavedUsed)
            memset(gSaved, 0, sizeof(gSaved));
        gSavedUsed = gSavedHidden = 0;
        gSavePoolUsed = 0;
        __atomic_store_n(&gSaveLock, 0, __ATOMIC_RELEASE);
        return;
    }
    struct Saved *s = saved_entry(node, !keep);
    int built = 0;
    for (u32 i = 0; i < n && !built; i++)
        built = bones[i * 8 + 3] != 0.0f;
    if (s && keep && !s->shown) {
        if (!built)
            memcpy(bones, s->bones, (s->count < n ? s->count : n) * 32);
        s->shown = 1;
        gSavedHidden--;
    } else if (s && !keep) {
        if (built || s->shown) {
            if (s->capacity < n) {
                if (!gSavePool)
                    gSavePool = VirtualAlloc(0, SAVE_POOL, 0x3000, 0x04);
                if (!gSavePool || gSavePoolUsed + n * 32 > SAVE_POOL) {
                    __atomic_store_n(&gSaveLock, 0, __ATOMIC_RELEASE);
                    return;  // out of room: left drawn rather than lost
                }
                s->bones = (float *)(gSavePool + gSavePoolUsed);
                s->capacity = n;
                gSavePoolUsed += n * 32;
            }
            memcpy(s->bones, bones, n * 32);
            s->count = n;
            if (s->shown)
                gSavedHidden++;
            s->shown = 0;
        }
        // Scale 0 alone leaves triangles spanning between bones: every bone goes to the first one too. Culling uses
        // the model's bounds about the entity, not its bones, so the hook keeps running for the node.
        float x = bones[0], y = bones[1], z = bones[2];
        for (u32 i = 0; i < n; i++) {
            bones[i * 8] = x;
            bones[i * 8 + 1] = y;
            bones[i * 8 + 2] = z;
            bones[i * 8 + 3] = 0.0f;
        }
    }
    __atomic_store_n(&gSaveLock, 0, __ATOMIC_RELEASE);
}

#define QUERY_CHUNK 256
struct Query {
    char magic[4];
    u32 found, total, first, count;
    i32 tickcount;
    float curtime;
    float origin[3];
    char model[96];
    u8 data[QUERY_CHUNK * 64];
};
#define QUERY_HEAD __builtin_offsetof(struct Query, data)

// The node's scene object while the entity at `index` still owns that node (an entity removed behind Blender's back
// frees it), else 0.
static uptr live_scene_object(uptr node, u32 index) {
    uptr list, chunk, instance, scene_node, link, link_node, object;
    uptr identity;
    if (!gEntityList || !safe_read(gEntityList, &list, 8) || !list || !safe_read(list + 8 * (index >> 9), &chunk, 8) ||
        !chunk)
        return 0;
    identity = chunk + IDENTITY_STRIDE * (index & 511);
    if (!safe_read(identity, &instance, 8) || !instance || !safe_read(instance + ENTITY_SCENE_NODE, &scene_node, 8) ||
        scene_node != node || !safe_read(node + NODE_RENDER_LINK, &link, 8) ||
        !safe_read(link + LINK_NODE, &link_node, 8) || link_node != node ||
        !safe_read(link + LINK_SCENE_OBJECT, &object, 8) || !object)
        return 0;
    return object;
}

// The slot's transform as the scene object's matrix3x4; 0 when the slot is no transform slot (any more).
static int slot_matrix(struct Slot *slot, float m[12], uptr *node, u32 *index) {
    float t[8];
    u32 before, after;
    do {
        before = slot->lock;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        memcpy(t, slot->pose[0], sizeof(t));
        *node = slot->node;
        *index = slot->entity_index;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        after = slot->lock;
    } while ((before & 1) || before != after);
    if (!slot->active || !slot->transform)
        return 0;
    float x = t[4], y = t[5], z = t[6], w = t[7], s = t[3];
    float r[12] = {
        (1 - 2 * (y * y + z * z)) * s, 2 * (x * y - z * w) * s,       2 * (x * z + y * w) * s,       t[0],
        2 * (x * y + z * w) * s,       (1 - 2 * (x * x + z * z)) * s, 2 * (y * z - x * w) * s,       t[1],
        2 * (x * z - y * w) * s,       2 * (y * z + x * w) * s,       (1 - 2 * (x * x + y * y)) * s, t[2],
    };
    memcpy(m, r, sizeof(r));
    return 1;
}

static int floats_equal(const float *a, const float *b, u32 n) {
    for (u32 i = 0; i < n; i++)
        if (a[i] != b[i])
            return 0;
    return 1;
}

// Main thread, before the view is drawn: transform slots put their entity's scene object where Blender has it and
// let the game recompute its bounds (culling). The console ent_setpos the add-on also sends lands a server tick
// later and is interpolated after that; whenever the game rewrites the matrix for it, bounds_hook puts ours back.
static void place_transforms(void) {
    if (!gBoundsOriginal)
        return;
    for (u32 i = 0; i < POSE_SLOTS; i++) {
        struct Slot *slot = &gSlots[i];
        float m[12];
        uptr node;
        u32 index;
        if (!slot->active || !slot->transform || !slot_matrix(slot, m, &node, &index))
            continue;
        solo_matrix(index, m);
        uptr object = live_scene_object(node, index);
        slot->object = object;
        if (!object || floats_equal((const float *)(object + SCENE_OBJECT_MATRIX), m, 12))
            continue;
        memcpy((void *)(object + SCENE_OBJECT_MATRIX), m, sizeof(m));
        gBoundsOriginal(object);
    }
}

// The game calls this right after writing a scene object's matrix (any thread).
static void __fastcall bounds_hook(uptr object) {
    i64 now;
    QueryPerformanceCounter(&now);
    if (object && now - gLastPacket <= RELEASE_AFTER * gFrequency) {
        for (u32 i = 0; i < POSE_SLOTS; i++) {
            struct Slot *slot = &gSlots[i];
            float m[12];
            uptr node;
            u32 index;
            if (slot->object == object && slot->active && slot->transform && slot_matrix(slot, m, &node, &index)) {
                solo_matrix(index, m);
                memcpy((void *)(object + SCENE_OBJECT_MATRIX), m, sizeof(m));
            }
        }
    }
    gBoundsOriginal(object);
}

// The scene node of the entity at `index` (and the entity), or 0.
static uptr entity_node(u32 index, uptr *instance_out) {
    uptr list, chunk, instance, node, owner;
    if (!gEntityList || !safe_read(gEntityList, &list, 8) || !list || !safe_read(list + 8 * (index >> 9), &chunk, 8) ||
        !chunk || !safe_read(chunk + IDENTITY_STRIDE * (index & 511), &instance, 8) || !instance ||
        !safe_read(instance + ENTITY_SCENE_NODE, &node, 8) || !node || !safe_read(node + NODE_OWNER, &owner, 8) ||
        owner != instance)
        return 0;
    *instance_out = instance;
    return node;
}

#define GLOBALS_CURTIME 0x30  // CGlobalVarsBase::curtime (float): the interpolated time while drawing
#define GLOBALS_FRAMETIME 0x34  // CGlobalVarsBase::frametime (float)
#define GLOBALS_TICKCOUNT 0x44  // 64 per second; in a demo, demo tick = this - the demo's server_start_tick

static u64 __fastcall skeleton_hook(uptr node, u64 mask, u64 r8, u64 r9) {
    u64 result = gSkeletonOriginal(node, mask, r8, r9);
    i64 now;
    QueryPerformanceCounter(&now);
    int fresh = now - gLastPacket <= RELEASE_AFTER * gFrequency;
    if (fresh)
        pose_node(node);
    solo_node(node, fresh);
    return result;
}

// Routines that run on job threads all the time can't be patched with a multi-instruction jump like SetUpView.
// These start with a 5-byte instruction at a 16-aligned entry: one atomic 8-byte store puts a rel32 jump to a stub
// allocated within 2 GB of client.dll. Returns the trampoline that runs the original, or 0.
static void *install_entry_hook(uptr address, void *hook) {
    u8 *target = (u8 *)address;
    u8 *near = 0;
    for (uptr at = (address - 0x10000) & ~0xffffull; !near && at > address - 0x70000000; at -= 0x10000)
        near = VirtualAlloc((void *)at, 0x1000, 0x3000, 0x40);
    if (!near || address % 8)
        return 0;
    u8 *tramp = near, *stub = near + 32;
    memcpy(tramp, target, ENTRY_STOLEN);
    u8 *jump = tramp + ENTRY_STOLEN;  // jmp [rip+0]; dq target+5
    jump[0] = 0xff;
    jump[1] = 0x25;
    memset(jump + 2, 0, 4);
    uptr back = address + ENTRY_STOLEN;
    memcpy(jump + 6, &back, 8);
    stub[0] = 0xff;
    stub[1] = 0x25;
    memset(stub + 2, 0, 4);
    uptr to = (uptr)hook;
    memcpy(stub + 6, &to, 8);

    u64 word = *(volatile u64 *)target;
    i32 rel = (i32)((i64)stub - (i64)(target + 5));
    u8 *bytes = (u8 *)&word;
    bytes[0] = 0xe9;
    memcpy(bytes + 1, &rel, 4);
    DWORD old;
    if (!VirtualProtect(target, 8, 0x40, &old))
        return 0;
    __atomic_store_n((u64 *)target, word, __ATOMIC_SEQ_CST);
    VirtualProtect(target, 8, old, &old);
    FlushInstructionCache(GetCurrentProcess(), target, 8);
    return tramp;
}

static void apply(uptr view, const float *xyz, const float *angles) {
    memcpy((void *)(view + VIEW_ORIGIN), xyz, 12);
    memcpy((void *)(view + VIEW_ANGLES), angles, 12);
    memcpy((void *)(view + VIEW_AUX_ORIGIN), xyz, 12);
    memcpy((void *)(view + VIEW_AUX_ANGLES), angles, 12);
    memcpy((void *)(view + VIEW_EXTRA_ORIGIN), xyz, 12);
    // With bit 2 set the renderer builds this view from the aux pose instead (client 6913: test [view+0x551], 4
    // ahead of the reads of 0x554/0x560); cleared, the main pose drives everything.
    *(u8 *)(view + VIEW_FLAGS) &= (u8)~4u;
    gCache.basis(angles, (float *)gCache.forward, (float *)gCache.right, (float *)gCache.up);
    memcpy((void *)gCache.origin, xyz, 12);
    memcpy((void *)gCache.angles, angles, 12);
}

// Game time for frame-exact renders: frozen = host_framerate at a tiny step, a step = host_framerate for exactly one
// frame (set in one SetUpView, read by the next frame, reset in the next SetUpView). The engine floors a frame's
// time and runs more frames than it draws, so a frozen game still creeps on (~0.1 s a second at ~700 fps): each step
// aims at a target game time (the client's globals) instead, frozen time + n x the step seconds, so the creep is
// taken off the next step rather than added up.
// tier0's CCvar (VEngineCvar007, vtable through RTTI ".?AVCCvar@@"): slot 11 finds a cvar by name (hashes it with
// seed 0x31415926), slot 41 returns a cvar's data by index (0xffff = none).
#define CVAR_FIND_SLOT 11
#define CVAR_DATA_SLOT 41
// u16 index into tier0's cvar type table (0x58-byte entries named bool, int8, ..., int32 = 5, float32 = 9, float64 =
// 10, vector2 = 13, vector4 = 15); the setter reads it from the data at +0x28
#define CVAR_TYPE 0x28
#define CVAR_BOOL 0
#define CVAR_INT32 5
#define CVAR_FLOAT32 9
#define CVAR_FLOAT64 10
#define CVAR_VECTOR2 13
#define CVAR_VECTOR4 15
#define CVAR_VALUE 0x58
// Below ~1e-5 the game's auto exposure breaks while frozen (drops to black at random, then creeps back)
#define FROZEN_STEP 1e-4
#define FROZEN_FPS 60
// At host_timescale 1 every frame moves the clock by host_framerate + 2^-14 s, and the particles' catch-up
// (gParticleLag) kept that creep on the game clock: slow frames (Blender's depth of field, render layers) ran the
// world and materials up to 2.3x fast (Discord "time scale bug?"). At any other timescale a frame moves it by exactly
// host_framerate, negatives too (host_framerate itself isn't scaled). Frozen, the timescale is FROZEN_TIMESCALE and
// each frame steps FROZEN_STEP towards the time the last step landed on, so the clock holds however long Blender
// takes. The post effects (colour grading) read the frame time and drop out below ~FROZEN_STEP: frozen frames show
// them FROZEN_STEP.
#define FROZEN_TIMESCALE 0.5
static const u8 kCvarSetPrologue[16] = {0x4c, 0x89, 0x44, 0x24, 0x18, 0x48, 0x89, 0x4c,
                                        0x24, 0x08, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41};
struct CvarRef {
    u64 id;
    uptr data;
};
struct Cvar {
    struct CvarRef ref;
    u16 type;
};
typedef void *(__fastcall *CvarFindFn)(void *, u64 *, const char *, int);
typedef uptr(__fastcall *CvarDataFn)(void *, u64);
typedef void(__fastcall *CvarSetFn)(struct CvarRef *, int, const void *, void *, void *);
static CvarSetFn gCvarSet;
static struct Cvar gFramerate, gFpsMax, gFreezeParticles, gTimescale;
static void *gCvar;
static CvarFindFn gCvarFind;
static CvarDataFn gCvarData;

// Requested by the net thread, carried out by the main thread in setup_hook.
static volatile u32 gTimeFrozen, gStepRequest, gStepAbsolute;
static volatile float gStepSeconds;
static volatile double gStepTarget;  // absolute steps: the game time to reach
static struct {
    char magic[4];  // "DLRT"
    u32 available, frozen, step_done;
    double framerate;
    float game_time;  // client curtime, -1 without the globals
    float particle_lag;  // game seconds the particles sat out since the last step, which the next step adds
} gTime = {{'D', 'L', 'R', 'T'}};
static double gFramerateBefore, gFpsMaxBefore, gTimescaleBefore;
static double gAnchor = -1;  // frozen: the game time the clock is held at, -1 = not held (creeps as before)
static int gStepping;
static double gTimeTarget;

static int cvar_named(uptr data, const char *want, u64 len) {
    char name[64];
    uptr name_ptr;
    return data && len <= sizeof(name) && safe_read(data, &name_ptr, 8) && safe_read(name_ptr, name, len) &&
           bytes_equal((const u8 *)name, (const u8 *)want, len);
}

static int cvar_find(struct Cvar *out, const char *want) {
    u64 len = slen(want) + 1;
    out->ref.id = 0xffffffff;
    gCvarFind(gCvar, &out->ref.id, want, 0);
    out->ref.data = (out->ref.id & 0xffff) != 0xffff ? gCvarData(gCvar, out->ref.id) : 0;
    if (!cvar_named(out->ref.data, want, len)) {
        // The name lookup skips development-only cvars (the game's DOF settings): walk the cvar list by index the
        // way cvar-unhide-s2-citadel does, until the data lookup returns what it gives an invalid reference.
        uptr invalid = gCvarData(gCvar, 0xffffffff), data;
        out->ref.data = 0;
        for (u64 index = 0; index < 0xffff; index++) {
            data = gCvarData(gCvar, index);
            if (!data || data == invalid)
                break;
            if (cvar_named(data, want, len)) {
                out->ref.id = index;
                out->ref.data = data;
                break;
            }
        }
    }
    return out->ref.data && safe_read(out->ref.data + CVAR_TYPE, &out->type, 2);
}

static int cvar_scalar(const struct Cvar *c) {
    return c->type == CVAR_INT32 || c->type == CVAR_FLOAT32 || c->type == CVAR_FLOAT64;
}

static int resolve_cvars(void) {
    uptr tier0 = (uptr)GetModuleHandleW(L"tier0.dll"), cvar, table, find, data, set, text;
    u64 text_size;
    if (!tier0 || !section_range(tier0, ".text", &text, &text_size))
        return 0;
    Factory factory = (Factory)GetProcAddress((HANDLE)tier0, "CreateInterface");
    cvar = factory ? (uptr)factory("VEngineCvar007", 0) : 0;
    set = SIGNATURE(tier0, CVAR_SET);
    if (!cvar || !set || !safe_read(cvar, &table, 8) || !safe_read(table + CVAR_FIND_SLOT * 8, &find, 8) ||
        !within(find, 16, text, text_size) || !safe_read(table + CVAR_DATA_SLOT * 8, &data, 8) ||
        !within(data, 16, text, text_size) || !bytes_equal((const u8 *)set, kCvarSetPrologue, sizeof(kCvarSetPrologue)))
        return 0;
    gCvar = (void *)cvar;
    gCvarFind = (CvarFindFn)find;
    gCvarData = (CvarDataFn)data;
    if (!cvar_find(&gFramerate, "host_framerate") || !cvar_scalar(&gFramerate) || gFramerate.type == CVAR_INT32)
        return 0;
    gCvarSet = (CvarSetFn)set;
    if (!cvar_find(&gFpsMax, "fps_max") || !cvar_scalar(&gFpsMax)) {
        gFpsMax.ref.data = 0;
        log_line("fps_max not found or of an unknown type: frozen time creeps faster");
    }
    if (!cvar_find(&gTimescale, "host_timescale") || !cvar_scalar(&gTimescale) || gTimescale.type == CVAR_INT32) {
        gTimescale.ref.data = 0;
        log_line("host_timescale not found or of an unknown type: frozen time creeps");
    }
    if (!cvar_find(&gFreezeParticles, "r_freezeparticles") || gFreezeParticles.type != CVAR_BOOL) {
        gFreezeParticles.ref.data = 0;
        log_line("r_freezeparticles not found or not a bool: particles simulate between frozen steps");
    }
    return 1;
}

static int game_time(double *out) {
    uptr globals;
    if (!gClientGlobals || !safe_read(gClientGlobals, &globals, 8) || !globals)
        return 0;
    float t;
    if (!safe_read(globals + GLOBALS_CURTIME, &t, 4) || !(t >= 0))
        return 0;
    *out = t;
    return 1;
}

// This frame's CGlobalVarsBase::frametime, for what draws it (main thread, before the views render).
static void frametime_at_least(float seconds) {
    uptr globals;
    float now;
    if (gClientGlobals && safe_read(gClientGlobals, &globals, 8) && globals &&
        safe_read(globals + GLOBALS_FRAMETIME, &now, 4) && now < seconds)
        *(float *)(globals + GLOBALS_FRAMETIME) = seconds;
}

static double cvar_get(const struct Cvar *c) {
    uptr v = c->ref.data + CVAR_VALUE;
    return c->type == CVAR_INT32 ? *(int *)v : c->type == CVAR_FLOAT32 ? *(float *)v : *(double *)v;
}

static void cvar_set(struct Cvar *c, double value) {
    u8 typed[16] = {0};
    if (c->type == CVAR_INT32) {
        int i = (int)value;
        memcpy(typed, &i, 4);
    } else if (c->type == CVAR_FLOAT32) {
        float f = (float)value;
        memcpy(typed, &f, 4);
    } else {
        memcpy(typed, &value, 8);
    }
    // The engine's own setter keeps change callbacks and clamping.
    gCvarSet(&c->ref, 0, typed, (void *)(c->ref.data + CVAR_VALUE), 0);
}

static void framerate_set(double value) {
    cvar_set(&gFramerate, value);
}

// While frozen between relative steps (animation renders, Pause Game) particles simulate only on a step frame and
// the frame after it. Fed every 1e-4 frozen frame between 1/30 steps, verlet ropes (Midtown's
// path_particle_cable_default) blew up into long lines across the sky for a few frames. The game time they sit out
// (frozen time creeps, ~0.01 s a second) is added to the next step, so the particle clock lands on the step's target
// and the game clock runs ahead of it by that much. Absolute steps (replays, where the demo's game time must be exact)
// leave particles running.
#define PARTICLE_STEP_FRAMES 1
static u8 gFreezeParticlesBefore;
static int gParticleFrames, gParticlesHeld, gParticlesFree;
static double gParticleLag, gLagAtStep, gLagFrom = -1;

static void particles_frozen(int on) {
    gParticlesHeld = on;
    if (!gFreezeParticles.ref.data)
        return;
    u8 typed[16] = {0}, now = 0;
    typed[0] = on != 0;
    if (safe_read(gFreezeParticles.ref.data + CVAR_VALUE, &now, 1) && now == typed[0])
        return;
    gCvarSet(&gFreezeParticles.ref, 0, typed, (void *)(gFreezeParticles.ref.data + CVAR_VALUE), 0);
}

// Main thread only. A Blender that stops talking (crash, closed) gets the game clock back.
static void update_time(int talking) {
    static int tried;
    // tier0's cvar lookups take its cvar lock: only from the main thread, and not while the game is still
    // registering cvars during load (a worker-thread lookup then deadlocked the game).
    if (!tried && gStatus.views > 120) {
        tried = 1;
        gTime.available = resolve_cvars();
    }
    if (!gCvarSet)
        return;
    int frozen = gTimeFrozen && talking;
    double at;
    int have_time = game_time(&at);
    // the frame since the last call ran with the particles as they were set then
    if (gTime.frozen && gParticlesHeld && have_time && gLagFrom >= 0)
        gParticleLag += at - gLagFrom;
    gLagFrom = have_time ? at : -1;
    if (frozen && !gTime.frozen) {
        gFramerateBefore = cvar_get(&gFramerate);
        framerate_set(FROZEN_STEP);
        if (gFpsMax.ref.data) {
            gFpsMaxBefore = cvar_get(&gFpsMax);
            if (gFpsMaxBefore <= 0 || gFpsMaxBefore > FROZEN_FPS)
                cvar_set(&gFpsMax, FROZEN_FPS);
        }
        if (gTimescale.ref.data) {
            gTimescaleBefore = cvar_get(&gTimescale);
            cvar_set(&gTimescale, FROZEN_TIMESCALE);
        }
        gAnchor = gTimescale.ref.data && have_time ? at : -1;
        if (gFreezeParticles.ref.data)
            safe_read(gFreezeParticles.ref.data + CVAR_VALUE, &gFreezeParticlesBefore, 1);
        gParticleLag = gLagAtStep = 0;
        gParticleFrames = 0;
        gParticlesFree = 0;
        particles_frozen(gFreezeParticles.ref.data != 0);
        gTime.frozen = 1;
        gStepping = 0;
        gTime.step_done = gStepRequest;
        if (!game_time(&gTimeTarget))
            gTimeTarget = -1;
    } else if (!frozen && gTime.frozen) {
        framerate_set(gFramerateBefore);
        if (gTimescale.ref.data && cvar_get(&gTimescale) == FROZEN_TIMESCALE)
            cvar_set(&gTimescale, gTimescaleBefore);
        gAnchor = -1;
        if (gFpsMax.ref.data && cvar_get(&gFpsMax) != gFpsMaxBefore)
            cvar_set(&gFpsMax, gFpsMaxBefore);
        particles_frozen(gFreezeParticlesBefore);
        gParticlesHeld = 0;
        gTime.frozen = 0;
        gStepping = 0;
        gTime.step_done = gStepRequest;
    }
    if (frozen && gStepping) {
        framerate_set(FROZEN_STEP);
        if (gAnchor >= 0 && have_time)
            gAnchor = at;
        gParticleFrames = PARTICLE_STEP_FRAMES;
        gStepping = 0;
        gTime.step_done = gStepRequest;
    } else if (frozen && gStepRequest != gTime.step_done) {
        double seconds = gStepSeconds;
        gParticlesFree = gStepAbsolute;
        if (have_time && (gStepAbsolute || gTimeTarget >= 0)) {
            gTimeTarget = gStepAbsolute ? gStepTarget : gTimeTarget + gStepSeconds;
            seconds = gTimeTarget - at;
            if (!gStepAbsolute && gFreezeParticles.ref.data)
                seconds += gParticleLag;
        }
        gLagAtStep = gParticleLag;
        framerate_set(seconds < FROZEN_STEP ? FROZEN_STEP : seconds > 1 ? 1 : seconds);
        particles_frozen(0);
        gStepping = 1;
    }
    if (frozen && !gStepping && gAnchor >= 0 && have_time)
        framerate_set(at > gAnchor ? -FROZEN_STEP : FROZEN_STEP);
    if (frozen && gAnchor >= 0)
        frametime_at_least(FROZEN_STEP);
    if (frozen && !gStepping) {
        if (gParticleFrames)
            gParticleFrames--;
        else
            particles_frozen(!gParticlesFree && gFreezeParticles.ref.data);
    }
    if (!gTime.frozen)
        gTime.step_done = gStepRequest;
    gTime.framerate = cvar_get(&gFramerate);
    gTime.particle_lag = gTime.frozen ? (float)(gParticleLag - gLagAtStep) : 0.0f;
    double now;
    gTime.game_time = game_time(&now) ? (float)now : -1.0f;
}

// Game settings Blender changes (the game's depth of field, ...), hidden cvars included. The bridge keeps each one's
// value from before the first change: a Blender that stops talking gets the user's values back until it talks
// again (then its own are set again), and op 3 hands them back for good.
#define SETTINGS_MAX 32
#define SETTINGS_PER_PACKET 8
struct SettingEntry {
    char name[48];
    u32 components, pad;
    double value[4];
};
struct SettingResult {
    i32 result;  // 0 ok, -1 no such setting, -2 a type the bridge can't set, -3 bridge without cvar access, -4 full
    u32 type;
    double value[4];  // the value now (after a set)
};
static struct {
    u32 request, op, count, pad;  // op 1 set, 2 read, 3 restore every changed setting
    struct SettingEntry entries[SETTINGS_PER_PACKET];
} gSetPending;
static volatile u32 gSetRequest;
static struct {
    char magic[4];  // "DLRG"
    u32 done, available, count;
    struct SettingResult results[SETTINGS_PER_PACKET];
} gSetReply = {{'D', 'L', 'R', 'G'}};
static struct {
    struct Cvar cvar;
    char name[48];
    u8 original[16], wanted[16];
} gSettings[SETTINGS_MAX];
static u32 gSettingCount;
static int gSettingsRestored;

static int setting_components(u16 type) {
    return type == CVAR_BOOL || cvar_scalar(&(struct Cvar){.type = type}) ? 1
           : type >= CVAR_VECTOR2 && type <= CVAR_VECTOR4 ? type - CVAR_VECTOR2 + 2
                                                           : 0;
}

static void setting_typed(u16 type, const double *value, u8 *typed) {
    memset(typed, 0, 16);
    if (type == CVAR_BOOL) {
        typed[0] = value[0] != 0;
    } else if (type == CVAR_INT32) {
        int i = (int)value[0];
        memcpy(typed, &i, 4);
    } else if (type == CVAR_FLOAT64) {
        memcpy(typed, value, 8);
    } else {
        for (int i = 0; i < setting_components(type); i++) {
            float f = (float)value[i];
            memcpy(typed + 4 * i, &f, 4);
        }
    }
}

static void setting_values(const struct Cvar *c, double *out) {
    u8 raw[16] = {0};
    safe_read(c->ref.data + CVAR_VALUE, raw, 16);
    memset(out, 0, 4 * sizeof(double));
    if (c->type == CVAR_BOOL)
        out[0] = raw[0] != 0;
    else if (c->type == CVAR_INT32)
        out[0] = *(int *)raw;
    else if (c->type == CVAR_FLOAT64)
        out[0] = *(double *)raw;
    else
        for (int i = 0; i < setting_components(c->type); i++)
            out[i] = ((float *)raw)[i];
}

static void setting_write(struct Cvar *c, const u8 *typed) {
    u8 now[16];
    if (safe_read(c->ref.data + CVAR_VALUE, now, 16) &&
        bytes_equal(now, typed, c->type == CVAR_BOOL ? 1 : 4u * setting_components(c->type) +
                                                              (c->type == CVAR_FLOAT64 ? 4 : 0)))
        return;
    gCvarSet(&c->ref, 0, typed, (void *)(c->ref.data + CVAR_VALUE), 0);
}

static void settings_restore(void) {
    for (u32 i = 0; i < gSettingCount; i++)
        setting_write(&gSettings[i].cvar, gSettings[i].original);
}

static void setting_run(u32 op, const struct SettingEntry *e, struct SettingResult *r) {
    char name[48];
    memcpy(name, e->name, sizeof(name));
    name[47] = 0;
    struct Cvar c;
    u32 slot = 0;
    while (slot < gSettingCount && !bytes_equal((const u8 *)gSettings[slot].name, (const u8 *)name, slen(name) + 1))
        slot++;
    if (slot < gSettingCount)
        c = gSettings[slot].cvar;
    else if (!cvar_find(&c, name)) {
        r->result = -1;
        return;
    }
    r->type = c.type;
    if (!setting_components(c.type)) {
        r->result = -2;
        return;
    }
    if (op == 1) {
        if (slot == gSettingCount) {
            if (gSettingCount == SETTINGS_MAX) {
                r->result = -4;
                return;
            }
            gSettings[slot].cvar = c;
            memcpy(gSettings[slot].name, name, sizeof(name));
            safe_read(c.ref.data + CVAR_VALUE, gSettings[slot].original, 16);
            gSettingCount++;
        }
        setting_typed(c.type, e->value, gSettings[slot].wanted);
        setting_write(&gSettings[slot].cvar, gSettings[slot].wanted);
    }
    setting_values(&c, r->value);
}

// Main thread, after update_time.
static void settings_update(int talking) {
    if (!talking && !gSettingsRestored) {
        settings_restore();
        gSettingsRestored = 1;
    } else if (talking && gSettingsRestored) {
        for (u32 i = 0; i < gSettingCount; i++)
            setting_write(&gSettings[i].cvar, gSettings[i].wanted);
        gSettingsRestored = 0;
    }
    u32 request = __atomic_load_n(&gSetRequest, __ATOMIC_ACQUIRE);
    if (request == gSetReply.done)
        return;
    u32 op = gSetPending.op, count = gSetPending.count < SETTINGS_PER_PACKET ? gSetPending.count : SETTINGS_PER_PACKET;
    memset(gSetReply.results, 0, sizeof(gSetReply.results));
    gSetReply.available = gCvarSet != 0;
    gSetReply.count = count;
    if (!gCvarSet) {
        for (u32 i = 0; i < count; i++)
            gSetReply.results[i].result = -3;
    } else if (op == 3) {
        settings_restore();
        gSettingCount = 0;
    } else {
        for (u32 i = 0; i < count; i++)
            setting_run(op, &gSetPending.entries[i], &gSetReply.results[i]);
    }
    __atomic_store_n(&gSetReply.done, request, __ATOMIC_RELEASE);
}

// Load a resource the map's manifest doesn't list, without a map load: the engine's own just-in-time path
// (engine2 calls it with the name "JustInTimeManifest" when status is 0). IResourceSystem (ResourceSystem013)
// slots of resourcesystem 6864: 41 BlockingLoadResourceByNameIntoJustInTimeManifest(name, debug name), 51 status by
// name (0 not in the system, 3 resident). The name is engine2's resource name, filled by its RESOURCE_NAME routine.
#define RS_JIT_SLOT 41
#define RS_STATUS_SLOT 51
static const u8 kJitPrologue[16] = {0x40, 0x53, 0x55, 0x57, 0x48, 0x81, 0xec, 0x80,
                                    0x00, 0x00, 0x00, 0x48, 0x8b, 0x01, 0x49, 0x8b};
struct ResourceName {
    i32 length;     // CBufferString
    u32 allocated;  // bit 30: the text is inline, bit 31: may move to the heap
    char text[200];
    u64 hash[2];
};
_Static_assert(sizeof(struct ResourceName) == 0xe0, "engine2 resource name layout");
typedef uptr(__fastcall *JitLoadFn)(void *, struct ResourceName *, const char *);
typedef i32(__fastcall *ResourceStatusFn)(void *, struct ResourceName *);
typedef u8(__fastcall *ResourceNameFn)(struct ResourceName *, const char *);
typedef void(__fastcall *PurgeFn)(struct ResourceName *, int);
static volatile u32 gJitRequest;
static char gJitPath[256];
static struct {
    char magic[4];  // "DLRJ"
    u32 done, available;
    i32 before, after;
    u32 pad;
    u64 handle;
} gJit = {{'D', 'L', 'R', 'J'}};

static struct {
    void *system;
    JitLoadFn load;
    ResourceStatusFn status;
    PurgeFn purge;
    ResourceNameFn set_name;
} gRes;

static void resolve_jit(void) {
    HANDLE rs = GetModuleHandleW(L"resourcesystem.dll"), tier0 = GetModuleHandleW(L"tier0.dll");
    HANDLE engine = GetModuleHandleW(L"engine2.dll");
    gRes.set_name = engine ? (ResourceNameFn)SIGNATURE((uptr)engine, RESOURCE_NAME) : 0;
    Factory factory = rs ? (Factory)GetProcAddress(rs, "CreateInterface") : 0;
    uptr table = 0, fn_load = 0, fn_status;
    gRes.system = factory ? factory("ResourceSystem013", 0) : 0;
    gRes.purge = tier0 ? (PurgeFn)GetProcAddress(tier0, "?Purge@CBufferString@@QEAAXH@Z") : 0;
    if (gRes.system && gRes.purge && gRes.set_name && safe_read((uptr)gRes.system, &table, 8) &&
        safe_read(table + RS_JIT_SLOT * 8, &fn_load, 8) && safe_read(table + RS_STATUS_SLOT * 8, &fn_status, 8) &&
        bytes_equal((const u8 *)fn_load, kJitPrologue, sizeof(kJitPrologue))) {
        gRes.load = (JitLoadFn)fn_load;
        gRes.status = (ResourceStatusFn)fn_status;
    } else {
        char note[128] = "jit load: resource system slots differ (game update?) ";
        u64 n = slen(note);
        uptr values[3] = {(uptr)gRes.system, gRes.system ? table - (uptr)rs : 0,
                          gRes.system ? fn_load - (uptr)rs : 0};
        for (int v = 0; v < 3 && n < sizeof(note) - 18; v++, note[n++] = ' ')
            for (int shift = 36; shift >= 0; shift -= 4)
                note[n++] = "0123456789abcdef"[(values[v] >> shift) & 15];
        note[n - 1] = 0;
        log_line(note);
    }
    gJit.available = gRes.load != 0;
}

// Main thread. path: the resource's name as the game writes it ("models/props/barrel_03.vmdl", no _c). Returns its
// status after (3: resident), -1 when the resource system isn't there; before, if given, its status before.
static i32 resource_load(const char *path, int query, i32 *before, u64 *handle) {
    static int tried;
    if (!tried) {
        tried = 1;
        resolve_jit();
    }
    if (!gRes.load)
        return -1;
    static struct ResourceName name;
    memset(&name, 0, sizeof(name));
    name.allocated = 0xc0000000u | sizeof(name.text);
    gRes.set_name(&name, path);
    i32 was = gRes.status(gRes.system, &name);
    u64 loaded = was == 3 || query ? was == 3 : gRes.load(gRes.system, &name, "JustInTimeManifest");
    i32 after = gRes.status(gRes.system, &name);
    gRes.purge(&name, 0);
    if (before)
        *before = was;
    if (handle)
        *handle = loaded;
    return after;
}

static void jit_load(void) {
    if (!gJit.available)
        resource_load("", 1, 0, 0);
    u32 request = gJitRequest;
    if (request == gJit.done)
        return;
    gJit.handle = 0;
    gJit.before = -1;
    int query = gJitPath[0] == '?';  // status only
    gJit.after = resource_load(gJitPath + query, query, &gJit.before, &gJit.handle);
    if (gJit.after >= 0)
        log_line(gJitPath);
    gJit.done = request;
}

// Client-side entities, made the way the game's own CEntitySpawner<T>::Spawn sites do it (CTempEnts::PhysicsProp,
// client ragdolls): keyvalues, create by classname, have the resource service load what they use, queue the spawn
// and run the queue. A demo has no server for ent_create, so this is how replays get props, puppets and lights.
// They also outlive demo seeks (the networked entities are made anew). Keyvalues are all strings, like
// ent_create's. Client-only entities have indices >= 0x4000; only those can be moved or removed from here.
#define SPAWN_TEXT 2048
#define SPAWN_QUEUE 64
#define SYS_KV_ALLOCATOR 0xcf8
#define KV_CTOR_ALLOCATOR_CHECK 0x2f  // lea rax, [rcx+0xcf8] in the keyvalues ctor: the allocator it expects
#define KV_REFCOUNT 0x20
#define RS_PRECACHE_SLOT 35  // IGameResourceService::PrecacheEntitiesAndConfirmResourcesAreLoaded
#define IDENTITY_FLAGS 0x30
#define IDENTITY_SPAWN_FAILED (1u << 9)
#define CLIENT_ONLY_INDEX 0x4000
// The interpolation list (phase 0) whose pass works out C_BaseEntity's ready-to-draw (entity+0x3c5). A new entity's
// first pass is often too early and drops it unready; networked ones get put back by their next update, client-only
// ones are put back every frame until ready (or READY_SECONDS go by: a paused demo runs no passes).
#define READY_LIST 5
#define ENTITY_READY 0x3c5
#define READY_SECONDS 600
struct KeyId {
    u32 hash, minus_one;
    const char *name;
};
struct SpawnInfo {
    uptr identity, keyvalues;
    i32 hammer_id;
    u32 mask;
};
typedef uptr(__fastcall *CreateByNameFn)(uptr, i32, const char *, i32, i32, i32, u8);
typedef void(__fastcall *KvCtorFn)(uptr, uptr, u8);
typedef uptr(__fastcall *KvKeyFn)(uptr, const struct KeyId *);
typedef void(__fastcall *KvSetStringFn)(uptr, uptr, const char *);
typedef void(__fastcall *PrecacheFn)(uptr, u32, i32, const struct SpawnInfo *, const float *);
typedef void(__fastcall *QueueSpawnFn)(uptr, uptr, uptr);
typedef void(__fastcall *SystemFn)(uptr);
typedef u32(__fastcall *SpawnGroupFn)(uptr);
typedef void(__fastcall *EntityFn)(uptr);
typedef void(__fastcall *SetVectorFn)(uptr, const float *);
typedef void(__fastcall *InterpolateFn)(uptr, i32, i32);
typedef void *(__fastcall *AllocFn)(void *, u64);
#define SPAWN_OP_CREATE 1
#define SPAWN_OP_REMOVE 2
#define SPAWN_OP_MOVE 3  // origin and angles (pitch yaw roll) as 6 floats where the keyvalues go
#define SPAWN_OP_LIGHT 4  // a light's settings in place: two struct LightKeys (as it is, all zero to skip the check;
                          // as it becomes)
#define SPAWN_OP_TRACK_LIGHT 5  // a light the add-on made with ent_create: its shadows switch decal shadows off too
#define SPAWN_OP_EFFECT_AGE 6  // an info_particle_system's effect age in seconds, a float in the message
#define SPAWN_OP_BODYGROUP 7  // a model entity's bodygroup: the choice (i32) then the group name where the keyvalues go
#define SPAWN_OP_MATCH_METADATA 8  // a match's replay salts from the game coordinator: the match id (u64) where the
                                  // keyvalues go; the reply message holds the response's has-bits + fields
// The match metadata lookup's lea of its cache (rel32 at +17), checked against the cache class's vtable. The response
// (protobuf) keeps has-bits at +0x10 and its six u32 fields from +0x18.
#define METADATA_CACHE_LEA 14
#define METADATA_CALL 21  // call RequestCurrentData, checked by its first bytes: a twin calls one that waits in a
                          // coroutine, which crashes outside of one
#define METADATA_FIELDS 0x10
#define METADATA_FIELDS_SIZE 0x20
// C_BaseModelEntity::SetBodygroup(entity, group name, choice) finds the group by the murmur2 hash of its lowercased
// name: its second call (FindBodygroupByName) loads the hash seed, checked so a lookalike is never called.
#define BODYGROUP_FIND_CALL 40
#define BODYGROUP_SEED_SEARCH 0x40
// C_ParticleSystem -> its effect's particle collection (client 6883): CParticleProperty at +0x570, its effect list
// (size, memory), the first entry's effect, the effect's collection, the collection's own clock (what
// dumpparticlelist prints as Age: pre_sim_time included, runs with the client's real frame time, also while a
// demo is paused and resumed for a moment).
#define PARTICLE_PROPERTY 0x570
#define PARTICLE_LIST_SIZE 0x10
#define PARTICLE_LIST_MEMORY 0x18
#define PARTICLE_LIST_EFFECT 0x18
#define PARTICLE_EFFECT_COLLECTION 0x20
#define PARTICLE_COLLECTION_AGE 0x40
// UTIL_Remove only stops a system's emission: its particles live on until they die, which in a paused demo (no
// simulation between pulses) can be many fires later. The stop with type 1 destroys them at once. Its read of
// m_bActive (movzx eax, byte [rbx+0xdb0]) is checked so a lookalike function is never called.
#define PARTICLE_STOP_DESTROY 1
#define PARTICLE_STOP_CHECK 0x1c
// C_OmniLight2 fields (client 6865), found by spawning lights that differ in one keyvalue. The add-on's idea of the
// current values must match them before anything is written: a moved field fails the check instead of corrupting.
#define LIGHT_COLOR_MODE 0xbb4
#define LIGHT_COLOR 0xbb8  // r g b a
#define LIGHT_BRIGHTNESS 0xbc0
#define LIGHT_DIRECT 0xbc8
#define LIGHT_SKIRT 0xcb4
#define LIGHT_SIZE 0xcbc  // 3 floats
#define LIGHT_RANGE 0xcc8
#define LIGHT_CAST_SHADOWS 0xcec
#define LIGHT_FOG 0xd18
#define LIGHT_INNER_ANGLE 0xf20
#define LIGHT_OUTER_ANGLE 0xf24
struct LightKeys {
    u8 color[4];
    i32 color_mode, direct, cast_shadows, fog;
    float brightness, skirt, size[3], range, inner_angle, outer_angle;
};
typedef void(__fastcall *LightUpdateFn)(uptr, u8);
typedef void(__fastcall *ParticleStopFn)(uptr, i32);
typedef void(__fastcall *SetBodygroupFn)(uptr, const char *, i32);
typedef uptr(__fastcall *MatchMetadataFn)(uptr, u64);
#define JOB_FREE 0
#define JOB_QUEUED 1
#define JOB_DONE 2
struct SpawnJob {
    volatile u32 state;
    u32 request, op, index;
    char classname[64];
    u32 text_size;
    char text[SPAWN_TEXT];  // key \0 value \0 ...
    i32 result;             // the entity index, -1 on failure
    char message[64];
};
static struct SpawnJob gJobs[SPAWN_QUEUE];
static volatile u32 gSpawnAvailable;
static struct {
    char magic[4];  // "DLRK"
    u32 request, state, available;
    i32 entity_index;
    char message[64];
} gSpawnReply = {{'D', 'L', 'R', 'K'}};

static u32 murmur2_lower(const char *key) {
    u32 n = (u32)slen(key), m = 0x5bd1e995, h = 0x31415926 ^ n;
    u8 b[4];
    const char *p = key;
    for (; n >= 4; n -= 4, p += 4) {
        for (int i = 0; i < 4; i++)
            b[i] = (u8)(p[i] >= 'A' && p[i] <= 'Z' ? p[i] + 32 : p[i]);
        u32 k = (u32)b[0] | (u32)b[1] << 8 | (u32)b[2] << 16 | (u32)b[3] << 24;
        k *= m;
        k ^= k >> 24;
        k *= m;
        h = h * m ^ k;
    }
    for (u32 i = 0; i < n; i++)
        b[i] = (u8)(p[i] >= 'A' && p[i] <= 'Z' ? p[i] + 32 : p[i]);
    switch (n) {
    case 3:
        h ^= (u32)b[2] << 16;  // fall through
    case 2:
        h ^= (u32)b[1] << 8;  // fall through
    case 1:
        h ^= b[0];
        h *= m;
    }
    h ^= h >> 13;
    h *= m;
    return h ^ (h >> 15);
}

static void job_note(struct SpawnJob *job, const char *text) {
    u64 n = slen(text);
    if (n > sizeof(job->message) - 1)
        n = sizeof(job->message) - 1;
    memcpy(job->message, text, n);
    job->message[n] = 0;
}

static struct {
    uptr system_ptr, resource_ptr;
    CreateByNameFn create;
    KvCtorFn kv_ctor;
    KvKeyFn kv_key;
    KvSetStringFn kv_set;
    QueueSpawnFn queue_spawn;
    SystemFn execute;
    SpawnGroupFn spawn_group;
    EntityFn remove;
    SetVectorFn set_origin, set_angles;
    InterpolateFn interpolate;
    LightUpdateFn light_update;
    ParticleStopFn particle_stop;
    uptr particle_vtable;
    SetBodygroupFn set_bodygroup;
    MatchMetadataFn match_metadata;
    void *mem;
    AllocFn alloc;
} gSpawnFns;

static int resolve_spawn(void) {
    HANDLE tier0 = GetModuleHandleW(L"tier0.dll");
    void **mem_var = tier0 ? (void **)GetProcAddress(tier0, "g_pMemAlloc") : 0;
    uptr vtable;
    gSpawnFns.system_ptr = SIGNATURE(gClient, ENT_SYSTEM);
    gSpawnFns.resource_ptr = SIGNATURE(gClient, RESOURCE_SERVICE);
    gSpawnFns.create = (CreateByNameFn)SIGNATURE(gClient, CREATE_BY_NAME);
    gSpawnFns.kv_ctor = (KvCtorFn)SIGNATURE(gClient, KV_CTOR);
    gSpawnFns.kv_key = (KvKeyFn)SIGNATURE(gClient, KV_KEY);
    gSpawnFns.kv_set = (KvSetStringFn)SIGNATURE(gClient, KV_SET_STRING);
    gSpawnFns.queue_spawn = (QueueSpawnFn)SIGNATURE(gClient, QUEUE_SPAWN);
    gSpawnFns.execute = (SystemFn)SIGNATURE(gClient, EXECUTE_QUEUED);
    gSpawnFns.spawn_group = (SpawnGroupFn)SIGNATURE(gClient, SPAWN_GROUP);
    gSpawnFns.remove = (EntityFn)SIGNATURE(gClient, ENT_REMOVE);
    gSpawnFns.set_origin = (SetVectorFn)SIGNATURE(gClient, ENT_SET_ORIGIN);
    gSpawnFns.set_angles = (SetVectorFn)SIGNATURE(gClient, NODE_SET_ANGLES);
    gSpawnFns.interpolate = (InterpolateFn)SIGNATURE(gClient, ENT_INTERPOLATE);
    gSpawnFns.light_update = (LightUpdateFn)SIGNATURE(gClient, LIGHT_UPDATE);
    static const u8 active_read[7] = {0x0f, 0xb6, 0x83, 0xb0, 0x0d, 0x00, 0x00};
    uptr stop = SIGNATURE(gClient, PARTICLE_STOP);
    if (stop && bytes_equal((const u8 *)stop + PARTICLE_STOP_CHECK, active_read, 7)) {
        gSpawnFns.particle_stop = (ParticleStopFn)stop;
        gSpawnFns.particle_vtable = rtti_vtable(gClient, ".?AVC_ParticleSystem@@");
    }
    uptr bodygroup = SIGNATURE(gClient, SET_BODYGROUP);
    i32 rel = 0;
    if (bodygroup && *(const u8 *)(bodygroup + BODYGROUP_FIND_CALL) == 0xe8 &&
        safe_read(bodygroup + BODYGROUP_FIND_CALL + 1, &rel, 4)) {
        static const u8 seed[6] = {0x41, 0xb8, 0x26, 0x59, 0x41, 0x31};  // mov r8d, 0x31415926
        const u8 *find = (const u8 *)(bodygroup + BODYGROUP_FIND_CALL + 5 + rel);
        u8 head[BODYGROUP_SEED_SEARCH];
        if (safe_read((uptr)find, head, sizeof(head)))
            for (u32 i = 0; i + 6 <= sizeof(head); i++)
                if (bytes_equal(head + i, seed, 6)) {
                    gSpawnFns.set_bodygroup = (SetBodygroupFn)bodygroup;
                    break;
                }
    }
    uptr metadata = SIGNATURE(gClient, MATCH_METADATA), cache_vtable = 0;
    static const u8 cache_lea[3] = {0x48, 0x8d, 0x0d};
    if (metadata && bytes_equal((const u8 *)metadata + METADATA_CACHE_LEA, cache_lea, 3) &&
        safe_read(metadata + METADATA_CACHE_LEA + 3, &rel, 4) &&
        safe_read(metadata + METADATA_CACHE_LEA + 7 + rel, &cache_vtable, 8) && cache_vtable &&
        cache_vtable == rtti_vtable(gClient, ".?AVCMatchMetadataAccessCache@@") &&
        *(const u8 *)(metadata + METADATA_CALL) == 0xe8 && safe_read(metadata + METADATA_CALL + 1, &rel, 4)) {
        // push rbx, rsi, rdi, r14, r15; sub rsp, 60h; mov r14, rcx
        static const u8 request[15] = {0x40, 0x53, 0x56, 0x57, 0x41, 0x56, 0x41, 0x57,
                                       0x48, 0x83, 0xec, 0x60, 0x4c, 0x8b, 0xf1};
        u8 head[sizeof(request)];
        if (safe_read(metadata + METADATA_CALL + 5 + rel, head, sizeof(head)) &&
            bytes_equal(head, request, sizeof(request)))
            gSpawnFns.match_metadata = (MatchMetadataFn)metadata;
        else
            log_line("match metadata: not the lookup that returns at once (game update?)");
    }
    static const u8 allocator_lea[7] = {0x48, 0x8d, 0x81, 0xf8, 0x0c, 0x00, 0x00};
    if (mem_var && safe_read((uptr)mem_var, &gSpawnFns.mem, 8) && gSpawnFns.mem &&
        safe_read((uptr)gSpawnFns.mem, &vtable, 8))
        safe_read(vtable + 8, &gSpawnFns.alloc, 8);
    return gSpawnFns.system_ptr && gSpawnFns.resource_ptr && gSpawnFns.create && gSpawnFns.kv_ctor &&
           gSpawnFns.kv_key && gSpawnFns.kv_set && gSpawnFns.queue_spawn && gSpawnFns.execute &&
           gSpawnFns.spawn_group && gSpawnFns.remove && gSpawnFns.set_origin && gSpawnFns.set_angles &&
           gSpawnFns.interpolate && gSpawnFns.alloc &&
           bytes_equal((const u8 *)gSpawnFns.kv_ctor + KV_CTOR_ALLOCATOR_CHECK, allocator_lea, 7);
}

// The client's entity at `index` (its instance), checked against its identity, or 0.
static uptr entity_instance(u32 index) {
    uptr instance, identity;
    u32 handle;
    if (!entity_node(index, &instance) || !safe_read(instance + ENTITY_IDENTITY, &identity, 8) ||
        !safe_read(identity + IDENTITY_HANDLE, &handle, 4) || (handle & 0x7fff) != index)
        return 0;
    return instance;
}

static uptr client_entity(u32 index) {
    return index < CLIENT_ONLY_INDEX ? 0 : entity_instance(index);
}

static const char *keyvalue(const char *text, u32 size, const char *wanted) {
    for (u32 at = 0; at < size && text[at];) {
        const char *key = text + at;
        at += (u32)slen(key) + 1;
        if (at >= size)
            break;
        const char *value = text + at;
        at += (u32)slen(value) + 1;
        u32 i = 0;
        while (key[i] && (key[i] | 32) == (wanted[i] | 32))
            i++;
        if (!key[i] && !wanted[i])
            return value;
    }
    return 0;
}

struct Unready {
    u32 index;
    i64 until;  // QueryPerformanceCounter, 0 for a free slot
};
static struct Unready gUnready[SPAWN_QUEUE];

static void watch_ready(u32 index) {
    struct Unready *slot = 0;
    i64 now;
    QueryPerformanceCounter(&now);
    for (u32 i = 0; i < SPAWN_QUEUE; i++) {
        if (gUnready[i].until && gUnready[i].index == index) {
            slot = &gUnready[i];
            break;
        }
        if (!slot && (!gUnready[i].until || gUnready[i].until < now))
            slot = &gUnready[i];
    }
    if (slot)
        slot->index = index, slot->until = now + READY_SECONDS * gFrequency;
}

// Main thread, every frame.
static void make_ready(void) {
    i64 now;
    QueryPerformanceCounter(&now);
    for (u32 i = 0; i < SPAWN_QUEUE; i++) {
        if (!gUnready[i].until)
            continue;
        uptr instance = client_entity(gUnready[i].index);
        u8 ready = 1;
        if (!instance || !safe_read(instance + ENTITY_READY, &ready, 1) || ready || gUnready[i].until < now) {
            gUnready[i].until = 0;
            continue;
        }
        gSpawnFns.interpolate(instance, READY_LIST, 0);
    }
}

static void create_entity(struct SpawnJob *job, uptr system) {
    uptr resource = 0, resource_vtable = 0, precache = 0;
    if (!safe_read(gSpawnFns.resource_ptr, &resource, 8) || !resource || !safe_read(resource, &resource_vtable, 8) ||
        !safe_read(resource_vtable + RS_PRECACHE_SLOT * 8, &precache, 8)) {
        job_note(job, "no resource service");
        return;
    }
    // Strings the keyvalues may keep pointers to: never freed (a few hundred bytes a spawn).
    char *text = gSpawnFns.alloc(gSpawnFns.mem, job->text_size + 1);
    char *classname = gSpawnFns.alloc(gSpawnFns.mem, sizeof(job->classname));
    uptr kv = (uptr)gSpawnFns.alloc(gSpawnFns.mem, 0x38);
    if (!text || !classname || !kv) {
        job_note(job, "out of memory");
        return;
    }
    memcpy(text, job->text, job->text_size);
    text[job->text_size] = 0;
    memcpy(classname, job->classname, sizeof(job->classname));
    gSpawnFns.kv_ctor(kv, system + SYS_KV_ALLOCATOR, 3);
    (*(volatile u16 *)(kv + KV_REFCOUNT))++;
    for (u32 at = 0; at < job->text_size && text[at];) {
        const char *key = text + at;
        at += (u32)slen(key) + 1;
        if (at > job->text_size)
            break;
        const char *value = text + at;
        at += (u32)slen(value) + 1;
        struct KeyId id = {murmur2_lower(key), 0xffffffffu, key};
        uptr slot = gSpawnFns.kv_key(kv, &id);
        if (slot)
            gSpawnFns.kv_set(kv, slot, value);
    }
    // The precache below only registers a model the map's manifests don't list (status 1), and the entity then
    // draws ERROR: load it first, the way engine2 does just in time.
    // A missing file loads too, as the ERROR model. Only the add-on's own models can be missing (game models are
    // picked from the VPKs' file list); those are loose files in the overlay, which a session end clears.
    const char *model = keyvalue(text, job->text_size, "model");
    static const char own[] = "models/dlrigs/";
    u32 own_model = 0;
    while (model && own[own_model] && (model[own_model] | 32) == own[own_model])
        own_model++;
    if (model && ((!own[own_model] && !overlay_has(model)) || resource_load(model, 0, 0, 0) == 0)) {
        job_note(job, "no such model");
        return;
    }
    // Same for a particle system's effect: one the map doesn't list makes the entity but never a system (a
    // missing file loads too, as an empty effect).
    const char *effect = keyvalue(text, job->text_size, "effect_name");
    if (effect && *effect)
        resource_load(effect, 0, 0, 0);
    // In the map's spawn group, like the game's own client entities.
    u32 spawn_group = gSpawnFns.spawn_group(system);
    uptr entity = gSpawnFns.create(system, (i32)spawn_group, classname, 0, -1, -1, 0), identity = 0;
    u32 handle = 0, flags = 0;
    if (!entity || !safe_read(entity + ENTITY_IDENTITY, &identity, 8) || !identity) {
        job_note(job, "unknown or not spawnable classname");
        return;
    }
    // movaps reads it
    static const float world[12] __attribute__((aligned(16))) = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    struct SpawnInfo info = {identity, kv, -1, 0x1ffff};
    ((PrecacheFn)precache)(resource, spawn_group, 1, &info, world);
    safe_read(identity + IDENTITY_FLAGS, &flags, 4);
    if (flags & IDENTITY_SPAWN_FAILED) {
        job_note(job, "its resources did not load");
        return;
    }
    gSpawnFns.queue_spawn(system, identity, kv);
    gSpawnFns.execute(system);
    safe_read(identity + IDENTITY_HANDLE, &handle, 4);
    job->result = (i32)(handle & 0x7fff);
    watch_ready((u32)job->result);
}

// Match maps (Midtown) render with decal shadows, which pick a deferred lighting shader variant without the shadow
// atlas: a spawned light draws its shadow map there but nothing samples it. Taking the branch that skips decal
// shadows selects the variant with dynamic shadows, at the cost of the blob shadows under heroes and units (the
// map's only sun-like shadows; its sun is baked and draws no cascades). So it is taken only while a spawned light
// casts shadows; the game reads the branch every frame.
#define SHADOW_LIGHTS 64
static struct {
    u32 index;
    uptr instance;  // 0 until found: a fresh entity may not be reachable by index yet
} gLights[SHADOW_LIGHTS];
static u8 *gDecalBranch;
static int gDecalSkipped;

static void find_decal_branch(void) {
    u8 *branch = (u8 *)SIGNATURE(gClient, DECAL_SHADOWS);
    if (branch && branch[0] == 0x74 && branch[-3] == 0x45 && branch[-2] == 0x84 && branch[-1] == 0xff)  // test r15b
        gDecalBranch = branch;
    else
        log_line("decal shadow switch not found: spawned lights cast no shadows in match maps");
}

static void track_light(u32 index) {
    for (u32 i = 0; i < SHADOW_LIGHTS; i++)
        if (gLights[i].index == index)
            return;
    for (u32 i = 0; i < SHADOW_LIGHTS; i++)
        if (!gLights[i].index) {
            gLights[i].index = index;
            gLights[i].instance = 0;
            return;
        }
}

static void forget_light(u32 index) {
    for (u32 i = 0; i < SHADOW_LIGHTS; i++)
        if (gLights[i].index == index)
            gLights[i].index = 0;
}

static void update_decal_shadows(void) {
    if (!gDecalBranch)
        return;
    int skip = 0;
    for (u32 i = 0; i < SHADOW_LIGHTS; i++) {
        if (!gLights[i].index)
            continue;
        uptr instance = entity_instance(gLights[i].index);
        if (gLights[i].instance && instance != gLights[i].instance) {  // gone (map change) or the index reused
            gLights[i].index = 0;
            continue;
        }
        gLights[i].instance = instance;
        i32 cast_shadows = 0;
        if (instance && safe_read(instance + LIGHT_CAST_SHADOWS, &cast_shadows, 4) && cast_shadows)
            skip = 1;
    }
    if (skip == gDecalSkipped)
        return;
    DWORD old;
    if (!VirtualProtect(gDecalBranch, 1, 0x40, &old))
        return;
    *(volatile u8 *)gDecalBranch = skip ? 0xeb : 0x74;  // jmp / je
    VirtualProtect(gDecalBranch, 1, old, &old);
    FlushInstructionCache(GetCurrentProcess(), gDecalBranch, 1);
    gDecalSkipped = skip;
    log_line(skip ? "decal shadows off: a spawned light casts shadows" : "decal shadows on");
}

static int light_keys(uptr instance, struct LightKeys *k) {
    return safe_read(instance + LIGHT_COLOR, k->color, 4) &&
           safe_read(instance + LIGHT_COLOR_MODE, &k->color_mode, 4) &&
           safe_read(instance + LIGHT_DIRECT, &k->direct, 4) &&
           safe_read(instance + LIGHT_CAST_SHADOWS, &k->cast_shadows, 4) &&
           safe_read(instance + LIGHT_FOG, &k->fog, 4) && safe_read(instance + LIGHT_BRIGHTNESS, &k->brightness, 4) &&
           safe_read(instance + LIGHT_SKIRT, &k->skirt, 4) && safe_read(instance + LIGHT_SIZE, k->size, 12) &&
           safe_read(instance + LIGHT_RANGE, &k->range, 4) &&
           safe_read(instance + LIGHT_INNER_ANGLE, &k->inner_angle, 4) &&
           safe_read(instance + LIGHT_OUTER_ANGLE, &k->outer_angle, 4);
}

// Main thread. Changing a light by respawning it leaves the scene dark for a frame or more (in a paused demo until
// the next pulse) and flickers while a slider is dragged; in place it changes on the next frame, paused or not.
static void set_light(struct SpawnJob *job, uptr instance) {
    struct LightKeys was, now, want;
    memcpy(&was, job->text, sizeof(was));
    memcpy(&want, job->text + sizeof(was), sizeof(want));
    static const struct LightKeys unchecked;
    int check = !bytes_equal((const u8 *)&was, (const u8 *)&unchecked, sizeof(was));
    if (!gSpawnFns.light_update || !light_keys(instance, &now) ||
        (check && !bytes_equal((const u8 *)&now, (const u8 *)&was, sizeof(now)))) {
        job_note(job, "light fields differ (game update?)");
        return;
    }
    memcpy((void *)(instance + LIGHT_COLOR), want.color, 4);
    *(i32 *)(instance + LIGHT_COLOR_MODE) = want.color_mode;
    *(i32 *)(instance + LIGHT_DIRECT) = want.direct;
    *(i32 *)(instance + LIGHT_CAST_SHADOWS) = want.cast_shadows;
    *(i32 *)(instance + LIGHT_FOG) = want.fog;
    *(float *)(instance + LIGHT_BRIGHTNESS) = want.brightness;
    *(float *)(instance + LIGHT_SKIRT) = want.skirt;
    memcpy((void *)(instance + LIGHT_SIZE), want.size, 12);
    *(float *)(instance + LIGHT_RANGE) = want.range;
    *(float *)(instance + LIGHT_INNER_ANGLE) = want.inner_angle;
    *(float *)(instance + LIGHT_OUTER_ANGLE) = want.outer_angle;
    gSpawnFns.light_update(instance, 1);
    job->result = (i32)job->index;
}

static void effect_age(struct SpawnJob *job, uptr instance) {
    i32 count = 0;
    uptr list = 0, effect = 0, collection = 0;
    float age = -1.0f;
    if (!safe_read(instance + PARTICLE_PROPERTY + PARTICLE_LIST_SIZE, &count, 4) || count <= 0 ||
        !safe_read(instance + PARTICLE_PROPERTY + PARTICLE_LIST_MEMORY, &list, 8) || !list ||
        !safe_read(list + PARTICLE_LIST_EFFECT, &effect, 8) || !effect ||
        !safe_read(effect + PARTICLE_EFFECT_COLLECTION, &collection, 8) || !collection ||
        !safe_read(collection + PARTICLE_COLLECTION_AGE, &age, 4) || !(age >= 0.0f && age < 1e6f)) {
        job_note(job, "no particle system");
        return;
    }
    memcpy(job->message, &age, 4);
    job->message[4] = 0;
    job->result = (i32)job->index;
}

// The game's cached answer for a match, or none yet: the lookup asks the GC once and the caller asks again later.
static void match_metadata(struct SpawnJob *job) {
    u64 match_id;
    if (!gSpawnFns.match_metadata) {
        job_note(job, "no match metadata function (game update?)");
        return;
    }
    if (job->text_size < 8) {
        job_note(job, "bad request");
        return;
    }
    memcpy(&match_id, job->text, 8);
    uptr response = gSpawnFns.match_metadata(0, match_id);
    if (!response) {
        job_note(job, "waiting");
        return;
    }
    if (!safe_read(response + METADATA_FIELDS, job->message, METADATA_FIELDS_SIZE)) {
        job_note(job, "unreadable answer");
        return;
    }
    job->result = 0;
}

static void run_job(struct SpawnJob *job, uptr system) {
    job->result = -1;
    job->message[0] = 0;
    if (job->op == SPAWN_OP_CREATE) {
        create_entity(job, system);
        if (job->result >= 0 && bytes_equal((const u8 *)job->classname, (const u8 *)"light_", 6))
            track_light((u32)job->result);
        return;
    }
    if (job->op == SPAWN_OP_TRACK_LIGHT) {
        track_light(job->index);
        job->result = (i32)job->index;
        return;
    }
    if (job->op == SPAWN_OP_MATCH_METADATA) {
        match_metadata(job);
        return;
    }
    uptr instance = client_entity(job->index), node;
    if (!instance) {
        job_note(job, "no client-only entity at that index");
        return;
    }
    if (job->op == SPAWN_OP_LIGHT) {
        if (job->text_size == 2 * sizeof(struct LightKeys))
            set_light(job, instance);
        else
            job_note(job, "bad request");
        return;
    }
    if (job->op == SPAWN_OP_EFFECT_AGE) {
        effect_age(job, instance);
        return;
    }
    if (job->op == SPAWN_OP_BODYGROUP) {
        i32 choice;
        if (!gSpawnFns.set_bodygroup) {
            job_note(job, "no bodygroup function (game update?)");
            return;
        }
        if (job->text_size < 6 || job->text_size > SPAWN_TEXT || job->text[job->text_size - 1]) {
            job_note(job, "bad request");
            return;
        }
        memcpy(&choice, job->text, 4);
        gSpawnFns.set_bodygroup(instance, job->text + 4, choice);
        job->result = (i32)job->index;
        return;
    }
    if (job->op == SPAWN_OP_REMOVE) {
        forget_light(job->index);
        uptr vtable = 0;
        if (gSpawnFns.particle_stop && gSpawnFns.particle_vtable && safe_read(instance, &vtable, 8) &&
            vtable == gSpawnFns.particle_vtable)
            gSpawnFns.particle_stop(instance, PARTICLE_STOP_DESTROY);
        gSpawnFns.remove(instance);
    } else if (job->op == SPAWN_OP_MOVE && job->text_size >= 24 && safe_read(instance + ENTITY_SCENE_NODE, &node, 8) &&
               node) {
        float values[6];
        memcpy(values, job->text, sizeof(values));
        gSpawnFns.set_origin(instance, values);
        gSpawnFns.set_angles(node, values + 3);
        watch_ready(job->index);
    } else {
        job_note(job, "bad request");
        return;
    }
    job->result = (i32)job->index;
}

// Main thread only (SetUpView): entity creation and spawning are main-thread work in the game too. Jobs run in the
// order they were sent.
static void spawn_entities(void) {
    static int tried;
    if (!tried) {
        tried = 1;
        gSpawnAvailable = resolve_spawn();
        if (!gSpawnAvailable)
            log_line("client entities: signatures not found (game update?)");
    }
    if (gSpawnAvailable)
        make_ready();
    update_decal_shadows();
    for (;;) {
        struct SpawnJob *next = 0;
        for (u32 i = 0; i < SPAWN_QUEUE; i++) {
            struct SpawnJob *job = &gJobs[i];
            if (__atomic_load_n(&job->state, __ATOMIC_ACQUIRE) == JOB_QUEUED &&
                (!next || (i32)(job->request - next->request) < 0))
                next = job;
        }
        if (!next)
            return;
        uptr system = 0;
        if (!gSpawnAvailable || !safe_read(gSpawnFns.system_ptr, &system, 8) || !system) {
            next->result = -1;
            job_note(next, "client entities unavailable");
        } else {
            run_job(next, system);
        }
        __atomic_store_n(&next->state, JOB_DONE, __ATOMIC_RELEASE);
    }
}

// Net thread: queue a request (once per request number) and reply with its state.
static void spawn_request(const u8 *packet, u32 n) {
    u32 request = *(const u32 *)(packet + 4);
    struct SpawnJob *job = 0, *oldest = 0;
    int oldest_free = 0;
    for (u32 i = 0; i < SPAWN_QUEUE && !job; i++) {
        struct SpawnJob *j = &gJobs[i];
        u32 state = __atomic_load_n(&j->state, __ATOMIC_ACQUIRE);
        if (state != JOB_FREE && j->request == request)
            job = j;
        else if (state == JOB_FREE && !oldest_free)
            oldest = j, oldest_free = 1;
        else if (state == JOB_DONE && !oldest_free && (!oldest || (i32)(j->request - oldest->request) < 0))
            oldest = j;
    }
    if (!job && oldest) {
        u32 size = n - 80;
        if (size > SPAWN_TEXT)
            size = SPAWN_TEXT;
        job = oldest;
        job->request = request;
        job->op = *(const u32 *)(packet + 8);
        job->index = *(const u32 *)(packet + 12);
        memcpy(job->classname, packet + 16, 64);
        job->classname[63] = 0;
        memcpy(job->text, packet + 80, size);
        job->text_size = size;
        job->result = -1;
        job->message[0] = 0;
        __atomic_store_n(&job->state, JOB_QUEUED, __ATOMIC_RELEASE);
    }
    gSpawnReply.request = request;
    gSpawnReply.available = gSpawnAvailable;
    gSpawnReply.state = job ? __atomic_load_n(&job->state, __ATOMIC_ACQUIRE) : JOB_FREE;
    gSpawnReply.entity_index = job && gSpawnReply.state == JOB_DONE ? job->result : -1;
    memcpy(gSpawnReply.message, job && gSpawnReply.state == JOB_DONE ? job->message : (job ? "" : "queue full"),
           job ? sizeof(gSpawnReply.message) : 11);
}

// Which main view a presented image shows. How far SetUpView runs ahead of the present that shows its view changes
// with load (measured: the pixels one present behind the state at the present, and in a 1280x720 demo level with
// it), so a tag taken at the present can name a camera the pixels don't show yet, or one they already left. Each
// bridge-driven view carries its number in the low bits of the origin's x (at most 15 ulp: ~0.01 units at 16000),
// and the scene system reads it back while it renders that view; the present after it shows it.
#define VIEW_MARKS 16
struct ViewMark {
    float origin[3];
    u32 applied_seq, step_done, views;
};
static struct ViewMark gViewMarks[VIEW_MARKS];
static volatile u32 gRenderedMark;  // the last rendered main view's mark + 1; 0 until one was seen
typedef u64(__fastcall *SceneViewFn)(uptr, u64, u64, u64);
static SceneViewFn gSceneViewOriginal;

static void mark_view(uptr view, u32 seq) {
    u32 mark = gStatus.views % VIEW_MARKS, bits;
    memcpy(&bits, (void *)(view + VIEW_ORIGIN), 4);
    bits = (bits & ~(u32)(VIEW_MARKS - 1)) | mark;
    memcpy((void *)(view + VIEW_ORIGIN), &bits, 4);
    memcpy((void *)(view + VIEW_AUX_ORIGIN), &bits, 4);
    memcpy((void *)(view + VIEW_EXTRA_ORIGIN), &bits, 4);
    struct ViewMark *m = &gViewMarks[mark];
    memcpy(m->origin, (void *)(view + VIEW_ORIGIN), 12);
    m->applied_seq = seq;
    m->step_done = gTime.step_done;
    m->views = gStatus.views;
}

// Any thread, once per scene view (shadow views too: their origins match no mark).
static u64 __fastcall scene_view_hook(uptr view, u64 a2, u64 a3, u64 a4) {
    float origin[3];
    u32 bits;
    if (view && safe_read(view + VIEW_ORIGIN, origin, 12)) {
        memcpy(&bits, origin, 4);
        u32 mark = bits % VIEW_MARKS;
        if (floats_equal(gViewMarks[mark].origin, origin, 3))
            gRenderedMark = mark + 1;
    }
    return gSceneViewOriginal(view, a2, a3, a4);
}

static struct Command main_command(void) {
    struct Command c;
    u32 before, after;
    do {
        before = gLock;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        c = gCommand;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        after = gLock;
    } while (before != after || (before & 1));
    return c;
}

#include "twoview.c"

static void vol_camera(uptr view);  // volume.c

static void __fastcall setup_hook(void *self, uptr opaque) {
    uptr caller = (uptr)__builtin_return_address(0);
    gOriginal(self, opaque);
    if (caller != gCaller || *(uptr *)self != gViewVtable)
        return;
    uptr view = (uptr)self + 0x10;
    gTwo.view_render = self;
    if (gTwo.pass != PASS_MAIN) {
        second_setup(view);
        return;
    }
    gStatus.views++;
    gStatus.width = *(i32 *)(view + VIEW_WIDTH);
    gStatus.height = *(i32 *)(view + VIEW_HEIGHT);
    memcpy(gStatus.game_origin, (void *)(view + VIEW_ORIGIN), 12);
    memcpy(gStatus.game_angles, (void *)(view + VIEW_ANGLES), 12);
    gStatus.game_fov = *(float *)(view + VIEW_FOV);
    gStatus.game_aspect = *(float *)(view + VIEW_ASPECT);
    i64 time_now;
    QueryPerformanceCounter(&time_now);
    update_time(time_now - gLastPacket <= RELEASE_AFTER * gFrequency);
    settings_update(time_now - gLastPacket <= RELEASE_AFTER * gFrequency);
    jit_load();
    spawn_entities();
    if (time_now - gLastPacket <= RELEASE_AFTER * gFrequency)
        place_transforms();

    struct Command c = main_command();
    i64 now;
    QueryPerformanceCounter(&now);
    if (!(c.flags & FLAG_OVERRIDE) || now - gLastPacket > RELEASE_AFTER * gFrequency) {
        vol_camera(view);
        return;
    }
    apply(view, c.origin, c.angles);
    if (c.fov > 1.0f && c.fov < 179.0f)
        *(float *)(view + VIEW_FOV) = c.fov;
    if (c.aspect > 0.01f)
        *(float *)(view + VIEW_ASPECT) = c.aspect;
    if (gSceneViewOriginal)
        mark_view(view, c.seq);
    gStatus.applied_seq = c.seq;
    vol_camera(view);
}

static int install_hook(void) {
    u8 *target = (u8 *)gSetup;
    u8 *tramp = VirtualAlloc(0, 64, 0x3000, 0x40);  // MEM_COMMIT|MEM_RESERVE, PAGE_EXECUTE_READWRITE
    if (!tramp)
        return 0;
    memcpy(tramp, target, STOLEN);
    u8 *jump = tramp + STOLEN;  // jmp [rip+0]; dq target+STOLEN
    jump[0] = 0xff;
    jump[1] = 0x25;
    memset(jump + 2, 0, 4);
    uptr back = (uptr)target + STOLEN;
    memcpy(jump + 6, &back, 8);
    gOriginal = (SetupFn)tramp;

    u8 patch[STOLEN];
    patch[0] = 0xff;
    patch[1] = 0x25;
    memset(patch + 2, 0, 4);
    uptr hook = (uptr)&setup_hook;
    memcpy(patch + 6, &hook, 8);
    patch[14] = 0x90;
    DWORD old;
    if (!VirtualProtect(target, STOLEN, 0x40, &old))
        return 0;
    // One 16-byte store would be atomic on x64 only if aligned; the main thread is not in SetUpView during the
    // loading screen this runs in.
    memcpy(target, patch, STOLEN);
    VirtualProtect(target, STOLEN, old, &old);
    FlushInstructionCache(GetCurrentProcess(), target, STOLEN);
    return 1;
}


// Extra resources in every map's load list (session manifest), so models, particles and NPCs the map doesn't use can
// be spawned for reference (unlisted ones draw as the ERROR model). Read from precache.txt beside this file, one
// path per line, at each manifest build: after editing it, a map load (`map <name>`) brings them in. As Modlock's
// GameRulesHooks: the original builds the manifest, then each path goes through the game's own add routine.
typedef i64(__fastcall *ManifestFn)(void *, void **);
typedef void(__fastcall *AddResourceFn)(const char *, void *);
static ManifestFn gManifestOriginal;
static AddResourceFn gAddResource;
#define MANIFEST_STOLEN 14  // mov [rsp+10h], rdx; mov [rsp+8], rcx; push rbp/rbx/rsi/rdi
static const u8 kManifestPrologue[MANIFEST_STOLEN] = {0x48, 0x89, 0x54, 0x24, 0x10, 0x48, 0x89, 0x4c,
                                                      0x24, 0x08, 0x55, 0x53, 0x56, 0x57};

static i64 __fastcall manifest_hook(void *self, void **args) {
    i64 result = gManifestOriginal(self, args);
    void *manifest = args ? *args : 0;
    WCHAR path[600];
    beside_module(path, L"precache.txt");
    HANDLE file = CreateFileW(path, 0x80000000, 1, 0, 3, 0x80, 0);  // GENERIC_READ, share read, OPEN_EXISTING
    if (!manifest || file == (HANDLE)-1)
        return result;
    static char text[65536];
    DWORD size = 0;
    ReadFile(file, text, sizeof(text) - 1, &size, 0);
    CloseHandle(file);
    text[size] = 0;
    int added = 0;
    for (char *line = text; *line;) {
        char *end = line;
        while (*end && *end != '\n' && *end != '\r')
            end++;
        char next = *end;
        *end = 0;
        if (end - line > 4) {
            gAddResource(line, manifest);
            added++;
        }
        line = next ? end + 1 : end;
    }
    char note[64] = "precache: added ";
    u64 n = slen(note);
    char digits[12];
    int d = 0;
    do
        digits[d++] = (char)('0' + added % 10);
    while ((added /= 10) && d < 11);
    while (d)
        note[n++] = digits[--d];
    note[n] = 0;
    log_line(note);
    return result;
}

// On the thread that loads server.dll, before any map: the first manifest build is the first map's.
static void install_manifest_hook(uptr server) {
    u8 *target = (u8 *)SIGNATURE(server, MANIFEST);
    gAddResource = (AddResourceFn)SIGNATURE(server, ADD_RESOURCE);
    if (!target || !gAddResource || !bytes_equal(target, kManifestPrologue, MANIFEST_STOLEN)) {
        log_line("precache hook: signatures not found");
        return;
    }
    u8 *tramp = VirtualAlloc(0, 64, 0x3000, 0x40);
    if (!tramp)
        return;
    memcpy(tramp, target, MANIFEST_STOLEN);
    u8 *jump = tramp + MANIFEST_STOLEN;
    jump[0] = 0xff;
    jump[1] = 0x25;
    memset(jump + 2, 0, 4);
    uptr back = (uptr)target + MANIFEST_STOLEN;
    memcpy(jump + 6, &back, 8);
    gManifestOriginal = (ManifestFn)tramp;
    u8 patch[MANIFEST_STOLEN];
    patch[0] = 0xff;
    patch[1] = 0x25;
    memset(patch + 2, 0, 4);
    uptr hook = (uptr)&manifest_hook;
    memcpy(patch + 6, &hook, 8);
    DWORD old;
    if (!VirtualProtect(target, MANIFEST_STOLEN, 0x40, &old))
        return;
    memcpy(target, patch, MANIFEST_STOLEN);
    VirtualProtect(target, MANIFEST_STOLEN, old, &old);
    FlushInstructionCache(GetCurrentProcess(), target, MANIFEST_STOLEN);
    log_line("precache hook installed");
}

#include "capture.c"
#include "resolution.c"

static DWORD WINAPI net_thread(void *arg) {
    (void)arg;
    u8 wsa[512];
    if (WSAStartup(0x0202, wsa)) {
        set_message("WSAStartup failed");
        return 0;
    }
    SOCKET s = socket(2, 2, 17);  // AF_INET, SOCK_DGRAM, IPPROTO_UDP
    struct sockaddr_in addr = {2, (u16)((BRIDGE_PORT >> 8) | ((BRIDGE_PORT & 0xff) << 8)), 0x0100007f};
    if (s == (SOCKET)~0ull || bind(s, &addr, sizeof(addr))) {
        set_message("could not bind the bridge port");
        return 0;
    }
    static u8 packet[65536];
    for (;;) {
        struct sockaddr_in from;
        int from_len = sizeof(from);
        int n = recvfrom(s, (char *)packet, sizeof(packet), 0, &from, &from_len);
        if (n < 4)
            continue;
        i64 now;
        QueryPerformanceCounter(&now);
        gLastPacket = now;
        if ((n == 16 || n == 28) && bytes_equal(packet, (const u8 *)"DLRT", 4)) {
            // frozen u32, step request u32 (a new value = advance once), step seconds f32 [, flags u32 (1: step to
            // the absolute game time f64 that follows), f64] -> gTime
            float seconds = *(const float *)(packet + 12);
            u32 flags = n == 28 ? *(const u32 *)(packet + 16) : 0;
            if (flags & 1) {
                gStepTarget = *(const double *)(packet + 20);
                gStepAbsolute = 1;
            } else {
                // polls for the same step don't cancel its absolute target before the game got to it
                if (*(const u32 *)(packet + 8) != gStepRequest)
                    gStepAbsolute = 0;
                if (seconds > 0 && seconds < 1)
                    gStepSeconds = seconds;
            }
            gStepRequest = *(const u32 *)(packet + 8);
            gTimeFrozen = *(const u32 *)(packet + 4);
            sendto(s, (const char *)&gTime, sizeof(gTime), 0, &from, from_len);
            continue;
        }
        if (n == 264 && bytes_equal(packet, (const u8 *)"DLRF", 4)) {
            // want u32, shared file path (Windows path, UTF-8)[256] -> capture status
            if (!gCap.path_set && packet[8]) {
                packet[263] = 0;
                // CP_UTF8: a user folder in the temp path may be non-ASCII
                if (MultiByteToWideChar(65001, 0, (const char *)packet + 8, -1, gCap.path, 290) > 0)
                    gCap.path_set = 1;
                else
                    cap_fail("the shared frame file path is not valid UTF-8");
            }
            gCap.wanted = *(const u32 *)(packet + 4);
            capture_status();
            sendto(s, (const char *)&gCapStatus, sizeof(gCapStatus), 0, &from, from_len);
            continue;
        }
        if ((n == 8 || n == 12) && bytes_equal(packet, (const u8 *)"DLRD", 4)) {
            // request u32 (a new value = one depth snapshot into <frame file>-depth), [flags u32: 1 a scene pass
            // target too, into <frame file>-hdr, bits 8-10 which (0 the HDR colour)] -> depth status
            u32 request = *(const u32 *)(packet + 4);
            if (request != gDepth.request) {
                u32 flags = n == 12 ? *(const u32 *)(packet + 8) : 0;
                gHdr.target = (flags >> 8) & 7;
                gHdr.wanted = flags & 1;
                if (gDepth.state == 3)
                    gDepth.state = 0;
                gDepth.request = request;
            }
            depth_status();
            sendto(s, (const char *)&gDepthStatus, sizeof(gDepthStatus), 0, &from, from_len);
            continue;
        }
        if ((n == 8 || n == 280) && bytes_equal(packet, (const u8 *)"DLRX", 4)) {
            // mode u32 (volume.c VOL_*, 0 off) [, near f32, seq u32 (a new value = upload the file again), file
            // size u64, volume file path (Windows path, UTF-8)[256]] -> "DLRX", mode, uploaded seq, volumes, frames
            // drawn, failed, message[64]
            if (n == 280) {
                WCHAR path[290];
                packet[279] = 0;
                if (MultiByteToWideChar(65001, 0, (const char *)packet + 24, -1, path, 290) > 0) {
                    while (__atomic_exchange_n(&gVol.path_lock, 1, __ATOMIC_ACQUIRE))
                        ;
                    memcpy(gVol.path, path, sizeof(path));
                    gVol.file_size = *(const u64 *)(packet + 16);
                    __atomic_store_n(&gVol.path_lock, 0, __ATOMIC_RELEASE);
                    gVol.near_z = *(const float *)(packet + 8);
                    __atomic_store_n(&gVol.want_seq, *(const u32 *)(packet + 12), __ATOMIC_RELEASE);
                }
            }
            u32 mode = *(const u32 *)(packet + 4);
            if (mode == VOL_PROBE && gVol.mode != VOL_PROBE)
                gVol.probe = 0;
            gVol.mode = mode;
            struct {
                char magic[4];
                u32 mode, uploaded, count, frames, failed;
                char message[64];
            } reply = {{'D', 'L', 'R', 'X'}, gVol.mode, gVol.uploaded_seq, gVol.count, gVol.frames_drawn, gVol.failed,
                       {0}};
            memcpy(reply.message, gVol.message, sizeof(reply.message));
            sendto(s, (const char *)&reply, sizeof(reply), 0, &from, from_len);
            continue;
        }
        if (n == 264 && bytes_equal(packet, (const u8 *)"DLRJ", 4)) {
            // request u32 (a new value = load once), resource path[256] -> gJit after the main thread ran it
            u32 request = *(const u32 *)(packet + 4);
            if (request != gJitRequest && request != gJit.done) {
                memcpy(gJitPath, packet + 8, 255);
                gJitPath[255] = 0;
                __atomic_store_n(&gJitRequest, request, __ATOMIC_RELEASE);
            }
            sendto(s, (const char *)&gJit, sizeof(gJit), 0, &from, from_len);
            continue;
        }
        if (n >= 80 && bytes_equal(packet, (const u8 *)"DLRK", 4)) {
            // request u32 (each new number runs once), op u32 (1 create, 2 remove, 3 move), entity index u32,
            // classname[64], then keyvalues "key\0value\0..." (create) or origin + angles f32[6] (move)
            // -> "DLRK", request, state (1 queued, 2 done), available, entity index, message[64]
            spawn_request(packet, (u32)n);
            sendto(s, (const char *)&gSpawnReply, sizeof(gSpawnReply), 0, &from, from_len);
            continue;
        }
        if ((n == 68 || n == 72) && bytes_equal(packet, (const u8 *)"DLRL", 4)) {
            // model substring[64] [, flags: 1 = with player pawns] -> "DLRL", count, entity indices (all with a
            // model when the substring is empty)
            static struct List list;
            char model[64];
            memcpy(model, packet + 4, 64);
            model[63] = 0;
            list.model = model;
            list.count = 0;
            walk_entities(list_visit, &list, n == 72 && (*(const u32 *)(packet + 68) & 1) ? PAWNS_WITH : PAWNS_SKIP);
            static u8 reply[8 + 4 * LIST_MAX];
            memcpy(reply, "DLRL", 4);
            memcpy(reply + 4, &list.count, 4);
            memcpy(reply + 8, list.indices, 4 * list.count);
            sendto(s, (const char *)reply, 8 + 4 * list.count, 0, &from, from_len);
            continue;
        }
        if (n == 4 && bytes_equal(packet, (const u8 *)"DLRS", 4)) {
            // -> "DLRS", tickcount, curtime, count, count x (index, origin, angles, model[100]) of every player pawn
            static struct {
                char magic[4];
                i32 tickcount;
                float curtime;
                struct Pawns p;
            } state;
            uptr globals;
            memcpy(state.magic, "DLRS", 4);
            state.tickcount = -1;
            state.curtime = -1;
            if (gClientGlobals && safe_read(gClientGlobals, &globals, 8) && globals) {
                safe_read(globals + GLOBALS_TICKCOUNT, &state.tickcount, 4);
                safe_read(globals + GLOBALS_CURTIME, &state.curtime, 4);
            }
            state.p.count = 0;
            walk_entities(pawn_visit, &state.p, PAWNS_ONLY);
            sendto(s, (const char *)&state, 16 + sizeof(struct PawnState) * state.p.count, 0, &from, from_len);
            continue;
        }
        if (n == 12 && bytes_equal(packet, (const u8 *)"DLRB", 4)) {
            // slot, first bone -> the slot's model skeleton from `first`, BIND_CHUNK bones at most per reply
            static struct {
                char magic[4];
                u32 total, first, count;
                struct {
                    float inv_bind[8];
                    i32 parent;
                    char name[60];
                } bones[BIND_CHUNK];
            } bind;
            u32 slot_index = *(const u32 *)(packet + 4), first = *(const u32 *)(packet + 8);
            uptr node = slot_index < POSE_SLOTS ? gSlots[slot_index].node : 0, handle, model = 0, names, parents, inv;
            memcpy(bind.magic, "DLRB", 4);
            bind.total = bind.count = 0;
            bind.first = first;
            if (node && safe_read(node + NODE_MODEL_STATE + STATE_MODEL, &handle, 8) && safe_read(handle, &model, 8) &&
                safe_read(model + MODEL_BONE_COUNT, &bind.total, 4) && bind.total <= MAX_BONES &&
                safe_read(model + MODEL_BONE_NAMES, &names, 8) && safe_read(model + MODEL_BONE_PARENTS, &parents, 8) &&
                safe_read(model + MODEL_INV_BIND, &inv, 8)) {
                for (u32 i = first; i < bind.total && bind.count < BIND_CHUNK; i++, bind.count++) {
                    uptr name;
                    i16 parent = -1;
                    memset(bind.bones[bind.count].name, 0, 60);
                    safe_read(inv + 32 * i, bind.bones[bind.count].inv_bind, 32);
                    safe_read(parents + 2 * i, &parent, 2);
                    bind.bones[bind.count].parent = parent;
                    if (safe_read(names + 8 * i, &name, 8))
                        safe_read(name, bind.bones[bind.count].name, 59);
                }
            } else {
                bind.total = 0;
            }
            sendto(s, (const char *)&bind, 16 + bind.count * sizeof(bind.bones[0]), 0, &from, from_len);
            continue;
        }
        if (n == 16 && bytes_equal(packet, (const u8 *)"DLRQ", 4)) {
            // entity index, first bone, what (0 = the world-space bones the game last built, 1 = parents + names)
            // -> "DLRQ", found, total, first, count, tickcount, curtime, origin[3], model[96], count x 32 bytes
            // (pos, scale, quat xyzw) or count x (i32 parent, name[60]). The game builds a skeleton only for
            // models on screen (ragdolls too): off screen the bones stay where they were last drawn.
            static struct Query q;
            u32 index = *(const u32 *)(packet + 4), first = *(const u32 *)(packet + 8);
            u32 what = *(const u32 *)(packet + 12);
            uptr instance, node = entity_node(index, &instance), bones, globals, handle, model, names, parents;
            u32 named = 0;
            memset(&q, 0, QUERY_HEAD);
            memcpy(q.magic, "DLRQ", 4);
            q.first = first;
            q.tickcount = -1;
            q.curtime = -1;
            if (gClientGlobals && safe_read(gClientGlobals, &globals, 8) && globals) {
                safe_read(globals + GLOBALS_TICKCOUNT, &q.tickcount, 4);
                safe_read(globals + GLOBALS_CURTIME, &q.curtime, 4);
            }
            u32 entry = what ? 64 : 32;
            if (node && node_model(node, q.model, sizeof(q.model)) &&
                safe_read(node + NODE_MODEL_STATE + STATE_BONE_COUNT, &q.total, 4) && q.total <= MAX_BONES) {
                q.found = 1;
                safe_read(node + NODE_ABS_ORIGIN, q.origin, 12);
                q.count = first < q.total ? q.total - first : 0;
                if (q.count > QUERY_CHUNK)
                    q.count = QUERY_CHUNK;
                if (!what) {
                    if (!safe_read(node + NODE_MODEL_STATE + STATE_BONES, &bones, 8) || !bones ||
                        !safe_read(bones + 32 * (u64)first, q.data, 32 * (u64)q.count))
                        q.count = 0;
                } else if (safe_read(node + NODE_MODEL_STATE + STATE_MODEL, &handle, 8) &&
                           safe_read(handle, &model, 8) && safe_read(model + MODEL_BONE_COUNT, &named, 4) &&
                           safe_read(model + MODEL_BONE_NAMES, &names, 8) &&
                           safe_read(model + MODEL_BONE_PARENTS, &parents, 8)) {
                    // the model state has more bones than the model skeleton names (Haze 167 of 120): the rest
                    // go nameless
                    for (u32 i = 0; i < q.count; i++) {
                        uptr name;
                        i16 parent = -1;
                        i32 wide;
                        u8 *out = q.data + 64 * i;
                        memset(out, 0, 64);
                        if (first + i < named) {
                            safe_read(parents + 2 * (u64)(first + i), &parent, 2);
                            if (safe_read(names + 8 * (u64)(first + i), &name, 8) && !safe_read(name, out + 4, 59)) {
                                // a short name near the end of a readable page
                                u64 room = 0x1000 - (name & 0xfff);
                                safe_read(name, out + 4, room < 59 ? room : 59);
                            }
                        }
                        wide = parent;
                        memcpy(out, &wide, 4);
                    }
                } else {
                    q.count = 0;
                }
            }
            sendto(s, (const char *)&q, (int)(QUERY_HEAD + entry * q.count), 0, &from, from_len);
            continue;
        }
        if (n >= 84 && bytes_equal(packet, (const u8 *)"DLRP", 4)) {
            // slot, entity index (0 = find by model), flags (1 = pose, 2 = transform: one entry for the whole model),
            // count, model substring[64], count x 32 bytes
            u32 slot_index = *(const u32 *)(packet + 4), wanted = *(const u32 *)(packet + 8);
            u32 flags = *(const u32 *)(packet + 12), count = *(const u32 *)(packet + 16);
            char model[64];
            memcpy(model, packet + 20, 64);
            model[63] = 0;
            struct {
                char magic[4];
                u32 found, entity_index, game_count;
                float origin[3];
                char model_name[96];
            } reply = {{'D', 'L', 'R', 'E'}};
            if (slot_index < POSE_SLOTS && count <= MAX_BONES && (u32)n == 84 + count * 32) {
                struct Slot *slot = &gSlots[slot_index];
                uptr node = slot->node;
                u32 index = slot->entity_index;
                char name[128];
                if (!node || (wanted && wanted != index) || !node_current(node, index) ||
                    !node_model(node, name, sizeof(name)) || !contains(name, model))
                    node = find_entity(model, wanted, slot_index, &index);
                __atomic_fetch_add(&slot->lock, 1, __ATOMIC_ACQ_REL);
                slot->node = node;
                slot->entity_index = index;
                slot->count = count;
                memcpy(slot->pose, packet + 84, count * 32);
                slot->transform = (flags & 2) != 0;
                slot->active = node && (flags & 1) && count && (!slot->transform || count == 1);
                __atomic_fetch_add(&slot->lock, 1, __ATOMIC_ACQ_REL);
                if (node && node_model(node, name, sizeof(name))) {
                    reply.found = 1;
                    reply.entity_index = index;
                    safe_read(node + NODE_MODEL_STATE + STATE_BONE_COUNT, &reply.game_count, 4);
                    safe_read(node + NODE_ABS_ORIGIN, reply.origin, 12);
                    memcpy(reply.model_name, name, sizeof(reply.model_name) - 1);
                }
            }
            sendto(s, (const char *)&reply, sizeof(reply), 0, &from, from_len);
            continue;
        }
        if (n >= 20 && bytes_equal(packet, (const u8 *)"DLRG", 4)) {
            // request u32 (each new number runs once), op u32 (1 set, 2 read, 3 restore all), count u32, pad u32,
            // count x (name[48], components u32, pad u32, f64[4]) -> gSetReply once the main thread ran it
            u32 request = *(const u32 *)(packet + 4);
            if (request != gSetRequest && request != gSetReply.done && gSetRequest == gSetReply.done &&
                (u32)n >= 20 + *(const u32 *)(packet + 12) * sizeof(struct SettingEntry)) {
                memcpy(&gSetPending, packet + 4, (u32)n - 4 < sizeof(gSetPending) ? (u32)n - 4 : sizeof(gSetPending));
                __atomic_store_n(&gSetRequest, request, __ATOMIC_RELEASE);
            }
            sendto(s, (const char *)&gSetReply, sizeof(gSetReply), 0, &from, from_len);
            continue;
        }
        if (n == 24 && bytes_equal(packet, (const u8 *)"DLRW", 4)) {
            // enable u32, clear colour f32[4] (linear HDR) -> forced scene clear state
            clear_request(packet);
            clear_status();
            sendto(s, (const char *)&gClearReply, sizeof(gClearReply), 0, &from, from_len);
            continue;
        }
        if (n >= 8 && bytes_equal(packet, (const u8 *)"DLRN", 4)) {
            // count u32, count x model path prefix[64] (count 0: hide nothing) -> "DLRN", count now hidden
            hide_request(packet, (u32)n);
            u8 reply[8] = {'D', 'L', 'R', 'N'};
            u32 count = gHide.count;
            memcpy(reply + 4, &count, 4);
            sendto(s, (const char *)reply, sizeof(reply), 0, &from, from_len);
            continue;
        }
        if (n >= 8 && bytes_equal(packet, (const u8 *)"DLRO", 4)) {
            // count u32, count x entity index u32 (count 0: everything again) -> "DLRO", count now solo
            solo_request(packet, (u32)n);
            u8 reply[8] = {'D', 'L', 'R', 'O'};
            u32 count = gSolo.count;
            memcpy(reply + 4, &count, 4);
            sendto(s, (const char *)reply, sizeof(reply), 0, &from, from_len);
            continue;
        }
        if (n >= 16 && bytes_equal(packet, (const u8 *)"DLRV", 4)) {
            static u8 reply[12 + 4096];
            int size = verts_request(packet, (u32)n, reply);
            sendto(s, (const char *)reply, size, 0, &from, from_len);
            continue;
        }
        if (n == sizeof(struct SecondView) && bytes_equal(packet, (const u8 *)"DLR2", 4)) {
            // struct SecondView -> struct SecondStatus (twoview.c)
            __atomic_fetch_add(&gSecondLock, 1, __ATOMIC_ACQ_REL);
            memcpy(&gSecond, packet, sizeof(struct SecondView));
            __atomic_fetch_add(&gSecondLock, 1, __ATOMIC_ACQ_REL);
            gSecondStatus.published = gTwoCap.out.published;
            sendto(s, (const char *)&gSecondStatus, sizeof(gSecondStatus), 0, &from, from_len);
            continue;
        }
        if ((n == 4 || n == 12) && bytes_equal(packet, (const u8 *)"DLRR", 4)) {
            resolution_request(packet, n == 12);
            sendto(s, (const char *)&gResStatus, sizeof(gResStatus), 0, &from, from_len);
            continue;
        }
        if (n == sizeof(struct Command) && bytes_equal(packet, (const u8 *)"DLRC", 4)) {
            __atomic_fetch_add(&gLock, 1, __ATOMIC_ACQ_REL);
            memcpy(&gCommand, packet, sizeof(struct Command));
            __atomic_fetch_add(&gLock, 1, __ATOMIC_ACQ_REL);
        }
        sendto(s, (const char *)&gStatus, sizeof(gStatus), 0, &from, from_len);
    }
}

static DWORD WINAPI worker(void *arg) {
    (void)arg;
    CloseHandle(CreateThread(0, 0, net_thread, 0, 0, 0));
    install_capture();
    HANDLE client = 0;
    for (int i = 0; i < 6000 && !client; i++) {
        client = GetModuleHandleW(L"client.dll");
        if (!client)
            Sleep(20);
    }
    if (!client) {
        gStatus.state = 2;
        set_message("client.dll never loaded");
        return 0;
    }
    gClient = (uptr)client;
    if (!resolve_client()) {
        gStatus.state = 2;
        set_message("client.dll signatures not found (game update?): camera hook not installed");
        return 0;
    }
    find_decal_branch();
    if (!resolve_camera_copy()) {
        gStatus.state = 2;
        set_message("camera cache layout differs: camera hook not installed");
        return 0;
    }
    if (!install_hook()) {
        gStatus.state = 2;
        set_message("could not patch SetUpView");
        return 0;
    }
    gStatus.state = 1;
    install_resolution();  // after resolve_client: client.dll's imports are bound by then
    if (!install_add_views_hook())
        second_fail("view B: the add-views routine differs (game update?)");
    uptr scenesystem = (uptr)GetModuleHandleW(L"scenesystem.dll");
    uptr scene_view = scenesystem ? SIGNATURE(scenesystem, SCENE_VIEW) : 0;
    if (scene_view)
        gSceneViewOriginal = (SceneViewFn)install_entry_hook(scene_view, (void *)&scene_view_hook);
    if (!gSkeleton || !gEntityList || !bytes_equal((const u8 *)gSkeleton, kSkeletonPrologue, sizeof(kSkeletonPrologue)))
        set_message("camera hook installed; skeleton routine differs: no posing");
    else if (!(gSkeletonOriginal = (SkeletonFn)install_entry_hook(gSkeleton, (void *)&skeleton_hook)))
        set_message("camera hook installed; could not patch the skeleton routine: no posing");
    else if (!gSceneBounds || !(gBoundsOriginal = (BoundsFn)install_entry_hook(gSceneBounds, (void *)&bounds_hook)))
        set_message("camera and pose hooks installed; scene bounds routine not found: models without bones lag");
    else
        set_message("camera, pose and transform hooks installed");
    return 0;
}

EXPORT void *CreateInterface(const char *name, int *result) {
    if (!gUnlockerFactory) {
        WCHAR path[600];
        // An older session layout chains through the cvar unlocker; otherwise load the game's server directly
        // (the add-on only sets cvars the release build shows).
        beside_module(path, L"dlr_unlocker.dll");
        HANDLE server = GetFileAttributesW(path) != 0xffffffffu ? LoadLibraryExW(path, 0, 0x8) : 0;
        if (!server) {
            game_server_dll(path);
            server = LoadLibraryExW(path, 0, 0x8);  // LOAD_WITH_ALTERED_SEARCH_PATH
        }
        if (server) {
            gUnlockerFactory = (Factory)GetProcAddress(server, "CreateInterface");
            gServer = (uptr)server;
        }
        if (!gUnlockerFactory) {
            if (result)
                *result = 1;
            return 0;
        }
    }
    if (has_insecure() && !__atomic_exchange_n(&gStarted, 1, __ATOMIC_ACQ_REL)) {
        WCHAR path[600];
        beside_module(path, L"dlr_bridge.log");
        gLog = CreateFileW(path, 0x40000000, 1, 0, 2, 0x80, 0);  // GENERIC_WRITE, share read, CREATE_ALWAYS
        log_line("dlr bridge loaded");
        if (gServer)
            install_manifest_hook(gServer);
        CloseHandle(CreateThread(0, 0, worker, 0, 0, 0));
    }
    return gUnlockerFactory(name, result);
}

BOOL WINAPI DllMain(HANDLE module, DWORD reason, void *reserved) {
    (void)reserved;
    if (reason == 1) {
        gModule = module;
        QueryPerformanceFrequency(&gFrequency);
    }
    return 1;
}
