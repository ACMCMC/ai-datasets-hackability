import os
import signal
import sys
import time

import pynvml

LIMIT = 0.90


def main(gpus, pids):
    pynvml.nvmlInit()
    handles = [pynvml.nvmlDeviceGetHandleByIndex(g) for g in gpus]
    while any(os.path.exists(f"/proc/{p}") for p in pids):
        for g, h in zip(gpus, handles):
            m = pynvml.nvmlDeviceGetMemoryInfo(h)
            if m.used / m.total > LIMIT:
                print(f"GPU {g} at {m.used / m.total:.1%} VRAM, killing {pids}", flush=True)
                for p in pids:
                    os.killpg(p, signal.SIGKILL) if os.path.exists(f"/proc/{p}") else None
                sys.exit(1)
        time.sleep(1)


if __name__ == "__main__":
    main(*[[int(x) for x in a.split(",")] for a in sys.argv[1:3]])
