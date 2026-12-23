"""Keeps a map build's memory down and fits it to what the machine has free."""
import ctypes
import sys

# what one process shrinking textures takes, and what is left alone for the rest of the machine
SHRINK_GB = 0.3
SPARE_GB = 2


def available_gb():
    """Memory that programs can still take without swapping, in GB, or None where it isn't known (macOS)."""
    try:
        if sys.platform == 'win32':
            class Status(ctypes.Structure):
                _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in ('total', 'available', 'total_page', 'available_page',
                                                            'total_virtual', 'available_virtual', 'extended')]
            status = Status(length=ctypes.sizeof(Status))
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return status.available / 2 ** 30
        with open('/proc/meminfo', encoding='ascii') as f:
            return next(int(line.split()[1]) for line in f if line.startswith('MemAvailable')) / 2 ** 20
    except (OSError, StopIteration, ValueError, AttributeError):
        return None


def return_freed_memory():
    """Has Blender's allocator (oneTBB's, on Windows and Linux) hand back what is freed instead of keeping it: up
    to 2 GB less in a Midtown import, as fast. malloc_trim doesn't reach it. Returns whether it worked."""
    try:
        if sys.platform == 'win32':
            kernel = ctypes.WinDLL('kernel32')
            kernel.GetModuleHandleW.restype = ctypes.c_void_p
            handle = kernel.GetModuleHandleW('tbbmalloc.dll')
            if not handle:
                return False
            tbb = ctypes.CDLL('tbbmalloc.dll', handle=handle)
        else:
            tbb = ctypes.CDLL('libtbbmalloc.so.2')
        set_mode = tbb.scalable_allocation_mode
        set_mode.argtypes = [ctypes.c_int, ctypes.c_ssize_t]
        soft_heap_limit = 1
        return set_mode(soft_heap_limit, 1) == 0
    except (OSError, AttributeError):
        return False


def shrink_jobs(most):
    """How many processes can shrink textures at once in the memory free now, up to `most`."""
    free = available_gb()
    return most if free is None else max(1, min(most, int((free - SPARE_GB) / SHRINK_GB)))
