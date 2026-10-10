"""Find which step of weight loading hangs: safetensors read vs host->device copy, by tensor size."""
import glob, os, sys, time, faulthandler
import torch
from safetensors import safe_open
faulthandler.dump_traceback_later(90, exit=True)

path = sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots/*/model.safetensors")))[0]
print("file", path, os.path.realpath(path), flush=True)
with safe_open(path, "pt", device="cpu") as f:
    keys = list(f.keys())
    sizes = {k: f.get_slice(k).get_shape() for k in keys}
    import math
    nb = {k: math.prod(s) * 2 for k, s in sizes.items()}
    big = sorted(keys, key=lambda k: -nb[k])[:3]
    small = [k for k in keys if 1e6 < nb[k] < 50e6][:2]
    print("largest:", [(k, sizes[k], round(nb[k] / 1024**3, 2)) for k in big], flush=True)
    def where(t):
        ptr = t.untyped_storage().data_ptr()
        for line in open("/proc/self/maps"):
            a, b = [int(v, 16) for v in line.split()[0].split("-")]
            if a <= ptr < b:
                return line.split()[-1] if len(line.split()) > 5 else "[anon]"
        return "?"
    for k in small + big:
        t = time.perf_counter(); x = f.get_slice(k)[...]; t1 = time.perf_counter() - t
        print(f"read {k} {tuple(x.shape)} {x.dtype} {nb[k]/1024**3:.2f} GB in {t1:.2f}s, storage in: {where(x)}", flush=True)
        t = time.perf_counter(); xc = x.clone(); y = xc.to("cuda"); torch.cuda.synchronize()
        print(f"  clone+h2d {time.perf_counter()-t:.2f}s (clone storage in {where(xc)})", flush=True)
        del y, xc
        t = time.perf_counter(); xp = x.pin_memory(); y = xp.to("cuda", non_blocking=True); torch.cuda.synchronize()
        print(f"  pin+h2d {time.perf_counter()-t:.2f}s", flush=True)
        del y, xp
    k = small[0]; x = f.get_slice(k)[...]
    print("now direct h2d of mmap-backed tensor (expected to hang)", flush=True)
    t = time.perf_counter(); y = x.to("cuda"); torch.cuda.synchronize()
    print(f"  direct h2d {time.perf_counter()-t:.2f}s", flush=True)
print("DONE", flush=True)
