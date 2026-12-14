"""Keep capture from consuming the recording filesystem's free-space reserve.

This module performs no deletion, imports no controller code, and changes no
motor behavior. Checks run on the recording writer, outside control callbacks.
"""
import errno
import math
import os
from pathlib import Path
import time

GIB = 1024 ** 3
DEFAULT_RESERVE_GIB = 10
ROW_OVERHEAD = 1024 ** 2  # TAR headers, buffered metadata and finalization.
PROBE_INTERVAL_S = 1


class RecordingDiskReserveError(OSError):
    def __init__(self, free_bytes, reserve_bytes, required_bytes):
        self.details = dict(free_bytes=free_bytes, reserve_bytes=reserve_bytes,
                            required_bytes=required_bytes)
        super().__init__(errno.ENOSPC,
                         'Recording stopped to preserve disk space: '
                         f'{free_bytes / GIB:.2f} GiB free; '
                         f'{reserve_bytes / GIB:g} GiB reserved. '
                         'Archive recordings or free space before recording again.')


class DiskBudget:
    def __init__(self, path, reserve_gib=None):
        self.path = Path(path)
        reserve_gib = float(os.environ.get('YAM_RECORDING_RESERVE_GIB', DEFAULT_RESERVE_GIB)
                            if reserve_gib is None else reserve_gib)
        if not math.isfinite(reserve_gib) or reserve_gib < 1:
            raise ValueError('Recording disk reserve must be finite and at least 1 GiB')
        self.reserve_bytes = math.ceil(reserve_gib * GIB)
        self._last_target = None
        self._last_probe = float('-inf')
        self._free = 0

    def check(self, required_bytes=0, *, path=None):
        if required_bytes < 0:
            raise ValueError('Negative recording size')
        target = Path(path) if path is not None else self.path
        # A new loose-file root may not exist yet. After creation, callers pass
        # the exact episode path; never fall back from a detached pinned drive.
        if path is None:
            while not target.exists() and target != target.parent:
                target = target.parent
        required = required_bytes + ROW_OVERHEAD
        now = time.monotonic()
        # exFAT statvfs measured ~14 ms on the Jetson. Charge every sample's
        # bytes (plus conservative overhead), but query the filesystem at most
        # once per second unless admission/path/remaining budget needs a refresh.
        if (path is None or target != self._last_target
                or now - self._last_probe >= PROBE_INTERVAL_S
                or self._free < self.reserve_bytes + required):
            fs = os.statvfs(target)
            self._free = fs.f_bavail * fs.f_frsize
            self._last_target, self._last_probe = target, now
        free = self._free
        if free < self.reserve_bytes + required:
            raise RecordingDiskReserveError(free, self.reserve_bytes, required)
        self._free -= required
        return free
