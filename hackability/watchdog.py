"""VRAM guard. `python -m hackability.watchdog GPUS PIDS` (comma-separated lists) watches the GPUs while the given process groups run and kills them when a GPU goes above LIMIT, the form every script uses.
`python -m hackability.watchdog` with no arguments is the standing guard: it watches all GPUs and, whenever one is above LIMIT, kills the process group of the largest of our own processes on it, until the GPU is below the limit."""
import os
import signal
import sys
import time

import pynvml

LIMIT = 0.92  # jobs are sized to stay under 90%; this is the point at which something is killed


def used(h):
    m = pynvml.nvmlDeviceGetMemoryInfo(h)
    return m.used / m.total


def main(gpus, pids):
    pynvml.nvmlInit()
    handles = [pynvml.nvmlDeviceGetHandleByIndex(g) for g in gpus]
    while any(os.path.exists(f"/proc/{p}") for p in pids):
        for g, h in zip(gpus, handles):
            if used(h) > LIMIT:
                print(f"GPU {g} at {used(h):.1%} VRAM, killing {pids}", flush=True)
                for p in pids:
                    os.killpg(p, signal.SIGKILL) if os.path.exists(f"/proc/{p}") else None
                sys.exit(1)
        time.sleep(1)


def guard():
    pynvml.nvmlInit()
    handles = [pynvml.nvmlDeviceGetHandleByIndex(g) for g in range(pynvml.nvmlDeviceGetCount())]
    print(f"[{time.strftime('%F %T')}] guard on {len(handles)} GPUs, limit {LIMIT:.0%}", flush=True)
    while True:
        for g, h in enumerate(handles):
            while used(h) > LIMIT:
                ours = [p for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h) if os.path.exists(f"/proc/{p.pid}") and os.stat(f"/proc/{p.pid}").st_uid == os.getuid()]
                if not ours:
                    break  # only processes of other users are on it: nothing we may kill
                big = max(ours, key=lambda p: p.usedGpuMemory or 0)
                print(f"[{time.strftime('%F %T')}] GPU {g} at {used(h):.1%} VRAM, killing process group {os.getpgid(big.pid)} (pid {big.pid}, {(big.usedGpuMemory or 0) / 2**30:.1f} GiB)", flush=True)
                os.killpg(os.getpgid(big.pid), signal.SIGKILL)
                time.sleep(3)
        time.sleep(1)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        guard()
    else:
        main(*[[int(x) for x in a.split(",")] for a in sys.argv[1:3]])
